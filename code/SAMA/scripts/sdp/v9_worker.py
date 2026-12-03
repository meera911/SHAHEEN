#!/usr/bin/env python3
"""GPU stages for SAMA-8B V9. Launch only through v9_controller.py (GPU 1 guard, lock, cooling).

  parity              recompute cached visual tokens for two videos and compare with the V3 cache
  features            extract the catalog-question visual tokens that are not cached yet
  train               fine-tune the language LoRA from design.json's initialization adapter (resumable per epoch)
  eval NAMES SPLIT    genuine multi-turn conversations for adapters NAMES (comma list) on dev|test
"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import v9_common as v9


def guard():
    from resume_work import GPU_UUID
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID or os.environ.get('V9_CONTROLLER_PID') != str(os.getppid()):
        raise SystemExit('Run through v9_controller.py (single-GPU guard).')
    import torch
    if torch.cuda.device_count() != 1:
        raise SystemExit('Only GPU 1 may be visible.')


def load_model():
    from run_sama import load_runtime, parse_args
    return load_runtime(parse_args(['--model', str(v9.MODEL), '--load-in-4bit', '--max-new-tokens', '96']))


def metadata(model):
    return SimpleNamespace(template=model.template, patch_token=model.patch_token, bot_name=model.bot_name,
                           token=model.img_context_token_id, gen_config=model.gen_config, stops=model.stop_criteria)


def design():
    return json.loads((v9.OUT / 'design.json').read_text())


def signature():
    return v9.sha256_file(v9.OUT / 'design.json')


def records_by_id():
    return {r['video_id']: r for r in v9.videos()}


# ---------------------------------------------------------------- visual tokens
def encode_video(model, record):
    import numpy as np
    import torch
    from run_sama import read_frames
    if v9.sha256_file(record['video']) != record['sha']:
        raise ValueError('Source video changed: ' + record['video_id'])
    indices = sorted(set(np.linspace(0, record['frames'] - 1, 32).round().astype(int).tolist()))
    images = read_frames(record['video'], indices)
    pixels = torch.stack([model.transformer(image) for image in images]).to('cuda', dtype=torch.float16)
    features = torch.cat([model.extract_feature(batch) for batch in pixels.split(2)], dim=0)
    dense = np.linspace(0, len(images) - 1, 5).round().astype(int).tolist()
    return features, dense, len(images)


def question_tokens(model, features, dense, count, question):
    import torch
    temporal = model.spatial_temporal_token_generation(features, [[question]], [count], None, None, None, None, None)
    return torch.cat([features[dense].flatten(0, 1), temporal[0].reshape(-1, features.shape[-1])], dim=0)


def stage_parity(model, tok):
    import torch
    records = v9.videos()
    chosen = [next(r for r in records if r['split'] == 'train'), next(r for r in records if r['split'] == 'validation')]
    results = []
    with torch.no_grad():
        for r in chosen:
            started = time.monotonic()
            features, dense, count = encode_video(model, r)
            encoded = time.monotonic() - started
            fresh = question_tokens(model, features, dense, count, v9.VIOLATION).float().cpu()
            cached = v9.load_visual(r, v9.VIOLATION).float()
            difference = (fresh - cached).abs()
            results.append(dict(video_id=r['video_id'], shape=list(fresh.shape), max_abs=float(difference.max()),
                                mean_abs=float(difference.mean()), cached_abs_mean=float(cached.abs().mean()),
                                cached_abs_max=float(cached.abs().max()), encode_seconds=round(encoded, 1)))
            del features
            gc.collect(); torch.cuda.empty_cache()
    # fp16 kernels may differ in the last bits; anything beyond 1% mean / 2% peak relative error is a real mismatch.
    passed = all(x['shape'] == [1312, 4096] and x['mean_abs'] <= .01 * x['cached_abs_mean']
                 and x['max_abs'] <= .02 * x['cached_abs_max'] for x in results)
    return dict(passed=passed, comparisons=results)


def stage_features(model, tok):
    import torch
    records = v9.videos()
    wanted = [(r, v9.CATALOG_QUESTIONS) for r in records]
    if design().get('normal_pre'):  # pre-violation segments used as 'no violation' clips (V11)
        wanted += [(r, v9.NORMAL_PRE_QUESTIONS) for r in v9.pre_violation_records(records, v9.catalog(), design()['normal_pre'])]
    jobs = [(r, [q for q in qs if not v9.feature_source(r, q).exists()]) for r, qs in wanted]
    jobs = [(r, qs) for r, qs in jobs if qs]
    started = time.monotonic()
    with torch.no_grad():
        for number, (r, questions) in enumerate(jobs, 1):
            v9.progress('features', video_id=r['video_id'], index=number, total=len(jobs),
                        elapsed_s=round(time.monotonic() - started))
            features, dense, count = encode_video(model, r)
            for question in questions:
                v9.save_feature(v9.v9_feature_path(r, question), question_tokens(model, features, dense, count, question),
                                question, r['sha'])
            del features
            gc.collect(); torch.cuda.empty_cache()
    missing = [(r['video_id'], q) for r, qs in wanted for q in qs if not v9.feature_source(r, q).exists()]
    return dict(passed=not missing, extracted_videos=len(jobs), missing=missing, seconds=round(time.monotonic() - started))


# ---------------------------------------------------------------- items, loss and generation
def build(meta, tok, question, visual, menu, kind, history, answer=None):
    from finetune_8b_v2_pilot import build_item
    row = dict(messages=[dict(content=question), dict(content=answer or 'x')] * 3, class_id=answer or 'SDP-01')
    return build_item(meta, tok, row, -1 if kind == 'id' else 0, visual, menu, history_override=list(history))


def example_loss(language, meta, tok, example, record, menu):
    import torch
    import finetune_sama_8b as engine
    from finetune_8b_v3 import allowed_category_tokens
    kind = 'id' if example['task'] == 'category_id' else 'chat'
    visual = v9.load_visual(record, example['question'])
    item = build(meta, tok, example['question'], visual, menu, kind, example['history'], example['answer'])
    values, labels = engine.embeddings(language, item, meta.token)
    with torch.autocast('cuda', dtype=torch.float16):
        kwargs = dict(inputs_embeds=values, attention_mask=torch.ones_like(labels), use_cache=False)
        if kind == 'chat':
            return language(**kwargs, labels=labels).loss
        # Category ID: supervise only the discriminative choices of the constrained decoder SHAHEEN uses.
        output = language(**kwargs)
        options = [tok.encode(f'SDP-{i:02d}', add_special_tokens=False) for i in range(1, 21)]
        target = tok.encode(example['answer'], add_special_tokens=False)
        eos = tok.encode(meta.template['SUFFIX'], add_special_tokens=False)[0]
        if item['input_ids'][item['prefix_length']:item['prefix_length'] + len(target)].tolist() != target:
            raise ValueError('Category token boundary differs from the decoder.')
        terms = []
        for j, token in enumerate(target):
            allowed = allowed_category_tokens(target[:j], options, tok.bos_token_id, eos)
            if len(allowed) > 1:
                logits = output.logits[0, item['prefix_length'] + j - 1, allowed].float()
                terms.append(-torch.log_softmax(logits, dim=0)[allowed.index(token)])
        return torch.stack(terms).mean()


def generation_args(meta, tok, kind):
    from finetune_8b_v3 import category_processor
    if kind == 'id':
        allowed = [tok.encode(f'SDP-{i:02d}', add_special_tokens=False) for i in range(1, 21)]
        eos = tok.encode(meta.template['SUFFIX'], add_special_tokens=False)[0]
        return dict(max_new_tokens=max(map(len, allowed)) + 2, do_sample=False, use_cache=True, bos_token_id=tok.bos_token_id,
                    eos_token_id=eos, pad_token_id=tok.eos_token_id,
                    logits_processor=[category_processor(allowed, tok.bos_token_id, eos)])
    return dict(generation_config=meta.gen_config, stopping_criteria=meta.stops, use_cache=True, bos_token_id=tok.bos_token_id)


def generate(language, meta, tok, question, visual, menu, kind, history=()):
    """Same prompt layout, decoding settings and precision as the SHAHEEN worker (Codex parity check, 9/9)."""
    import torch
    from run_sama import clean_prediction
    item = build(meta, tok, question, visual, menu, kind, history)
    ids = item['input_ids'][:item['prefix_length']].unsqueeze(0).cuda()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=kind == 'id'):
        values = language.get_input_embeddings()(ids)
        values[ids == meta.token] = visual.to(values)
        mask = torch.ones_like(ids, dtype=torch.long if kind == 'id' else torch.bool)
        result = language.generate(inputs_embeds=values, attention_mask=mask, return_dict_in_generate=True,
                                   **generation_args(meta, tok, kind))
    sequence = result.sequences[0].tolist()
    return clean_prediction(tok.decode(sequence, skip_special_tokens=kind == 'id').strip())


# ---------------------------------------------------------------- training
def stage_smoke(model, tok):
    """One forward/backward pass per training task type; nothing is updated or saved."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    d = design()
    records, cat = records_by_id(), v9.catalog()
    meta, menu = metadata(model), category_menu()
    language = engine.language_only(model, target_modules=d['lora']['targets'])
    loaded = set_peft_model_state_dict(language, load_file(str(v9.V6_ADAPTER / 'adapter_model.safetensors')))
    if loaded.unexpected_keys or any('lora_' in k for k in loaded.missing_keys):
        raise ValueError('Incomplete V6 initialization.')
    language.train()
    picked = {}
    for example in v9.epoch_plan(d, list(records.values()), cat, 0):
        picked.setdefault(example['task'], example)
    results = []
    for task, example in sorted(picked.items()):
        started = time.monotonic()
        loss = example_loss(language, meta, tok, example, records[example['video_id']], menu)
        loss.backward()
        torch.cuda.synchronize()
        results.append(dict(task=task, video_id=example['video_id'], question=example['question'], loss=float(loss.detach()),
                            history_turns=len(example['history']) // 2, seconds=round(time.monotonic() - started, 2)))
        del loss
    language.zero_grad(set_to_none=True)
    return dict(passed=len(results) == 8 and all(math.isfinite(x['loss']) for x in results), results=results,
                seconds_per_example=round(sum(x['seconds'] for x in results[1:]) / max(1, len(results) - 1), 2),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20))


def stage_train(model, tok):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    d = design()
    v9.STORE.mkdir(parents=True, exist_ok=True)
    init = Path(d['initialization']['adapter'])
    if v9.sha256_file(init / 'adapter_model.safetensors') != d['initialization']['sha256']:
        raise ValueError('Initialization adapter changed.')
    records, cat = records_by_id(), v9.catalog()
    if d.get('normal_pre'):
        records.update({r['video_id']: r for r in v9.pre_violation_records(list(records.values()), cat, d['normal_pre'])})
    all_records = list(records.values())
    meta, menu = metadata(model), category_menu()
    language = engine.language_only(model, target_modules=d['lora']['targets'])
    loaded = set_peft_model_state_dict(language, load_file(str(init / 'adapter_model.safetensors')))
    if loaded.unexpected_keys or any('lora_' in k for k in loaded.missing_keys):
        raise ValueError('Incomplete initialization.')
    language.train()
    torch.manual_seed(d['seed'])
    params = [p for n, p in language.named_parameters() if p.requires_grad]
    if any('lora_' not in n for n, p in language.named_parameters() if p.requires_grad):
        raise ValueError('Only adapter weights may train.')
    plans = [v9.epoch_plan(d, all_records, cat, e) for e in range(d['epochs'])]
    total_updates = sum(math.ceil(len(p) / d['accumulation']) for p in plans)

    def rate(update):
        if update < d['warmup_updates']:
            return d['learning_rate'] * (update + 1) / d['warmup_updates']
        progress = (update - d['warmup_updates']) / max(1, total_updates - d['warmup_updates'])
        return d['learning_rate'] * (d['min_lr_ratio'] + (1 - d['min_lr_ratio']) * .5 * (1 + math.cos(math.pi * progress)))

    optimizer = torch.optim.AdamW(params, lr=rate(0), weight_decay=d['weight_decay'])
    scaler = torch.cuda.amp.GradScaler(init_scale=16, growth_interval=1000)
    resume, epochs, update = v9.STORE / 'resume.pt', [], 0
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['signature'] != signature():
            raise ValueError('Resume state belongs to another design.')
        loaded = set_peft_model_state_dict(language, state['adapter'])
        if loaded.unexpected_keys or any('lora_' in k for k in loaded.missing_keys):
            raise ValueError('Incomplete resume state.')
        optimizer.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng']); torch.cuda.set_rng_state(state['cuda_rng'])
        epochs, update = state['epochs'], state['update']
        del state
    probe_name, probe = next((n, p) for n, p in language.named_parameters() if 'lora_B' in n and p.requires_grad)
    before = probe.detach().cpu().clone()
    started = time.monotonic()
    for epoch in range(len(epochs), d['epochs']):
        plan = plans[epoch]
        losses = {}
        steps = math.ceil(len(plan) / d['accumulation'])
        for step in range(steps):
            chunk = plan[step * d['accumulation']:(step + 1) * d['accumulation']]
            for group in optimizer.param_groups:
                group['lr'] = rate(update)
            for attempt in range(4):
                optimizer.zero_grad(set_to_none=True)
                values = []
                for example in chunk:
                    loss = example_loss(language, meta, tok, example, records[example['video_id']], menu)
                    if not torch.isfinite(loss):
                        raise ValueError(f"Non-finite loss: {example['task']} {example['video_id']}")
                    scaler.scale(loss / len(chunk)).backward()
                    values.append((example['task'], float(loss.detach())))
                    del loss
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(params, d['max_grad_norm'])
                scaler.step(optimizer); scaler.update()
                if torch.isfinite(norm):
                    break
            else:
                raise ValueError('Gradients stayed non-finite after 4 attempts.')
            update += 1
            for task, value in values:
                losses.setdefault(task, []).append(value)
            if step % 5 == 0 or step == steps - 1:
                v9.progress('train', epoch=epoch + 1, epochs=d['epochs'], step=step + 1, steps=steps, update=update,
                            total_updates=total_updates, lr=rate(update), grad_norm=float(norm),
                            recent_loss={t: round(sum(v[-10:]) / len(v[-10:]), 4) for t, v in losses.items()},
                            elapsed_s=round(time.monotonic() - started),
                            peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20))
        epochs.append(dict(epoch=epoch + 1, examples=len(plan), updates=steps,
                           mean_loss={t: round(sum(v) / len(v), 5) for t, v in losses.items()},
                           seconds=round(time.monotonic() - started)))
        engine.save_adapter(language, v9.STORE / f'epoch-{epoch + 1}')
        temporary = resume.with_suffix('.partial')
        torch.save(dict(signature=signature(), adapter={k: v.cpu() for k, v in get_peft_model_state_dict(language).items()},
                        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(), epochs=epochs, update=update), temporary)
        temporary.replace(resume)
        v9.save_json(v9.OUT / 'epochs.json', epochs)
    change = float((probe.detach().cpu() - before).abs().sum())
    engine.save_adapter(language, v9.STORE / 'adapter')
    return dict(epochs=epochs, updates=update, total_updates=total_updates, adapter=str(v9.STORE / 'adapter'),
                adapter_sha256=v9.sha256_file(v9.STORE / 'adapter/adapter_model.safetensors'), probe=probe_name,
                probe_change_l1_this_run=change, trainable_parameters=sum(p.numel() for p in params),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20))


# ---------------------------------------------------------------- evaluation
ADAPTERS = {'v6': v9.V6_ADAPTER, 'repair': v9.REPAIR_ADAPTER}
for _run in ('v9', 'v10', 'v11'):
    _store = v9.TRAINING / f'SAMA_8B_SHAHEEN_{_run.upper()}'
    ADAPTERS.update({_run: _store / 'adapter', **{f'{_run}-e{e}': _store / f'epoch-{e}' for e in range(1, 9)}})
ADAPTERS['base'] = v9.TRAINING / 'SAMA_8B_SHAHEEN_V11/base-zero'  # lora_B all zero = base SAMA-8B, same pipeline


def stage_eval(model, tok, names, split):
    from peft import PeftModel, set_peft_model_state_dict
    from safetensors.torch import load_file
    from finetune_8b_v2_pilot import category_menu
    meta, menu = metadata(model), category_menu()
    splits = design()['evaluation']['development'] if split == 'dev' else [design()['evaluation']['reserved_test']]
    records = [r for r in v9.videos() if r['split'] in splits]
    model.language_model.is_loaded_in_4bit = True
    language = PeftModel.from_pretrained(model.language_model, str(ADAPTERS[names[0]]), local_files_only=True).eval()
    model.language_model = None
    for module in model.children():
        module.to('cpu')
    summary = {}
    for name in names:
        weights = ADAPTERS[name] / 'adapter_model.safetensors'
        loaded = set_peft_model_state_dict(language, load_file(str(weights)))
        if loaded.unexpected_keys or any('lora_' in k for k in loaded.missing_keys):
            raise ValueError('Incomplete adapter: ' + name)
        sha = v9.sha256_file(weights)
        path = v9.OUT / 'eval' / f'{name}.{split}.json'
        run = json.loads(path.read_text()) if path.exists() else dict(adapter=name, adapter_sha256=sha, split=split, videos={})
        if run['adapter_sha256'] != sha:
            raise ValueError(f'Stale evaluation file for {name}; adapter changed.')
        for number, r in enumerate(records, 1):
            if r['video_id'] in run['videos']:
                continue
            v9.progress('eval', adapter=name, split=split, video_id=r['video_id'], index=number, total=len(records))
            reply = lambda q, kind='chat', h=(): generate(language, meta, tok, q, v9.load_visual(r, q), menu, kind, h)
            item = dict(class_id=r['class_id'], category_id=reply(v9.VIOLATION, 'id'), direct=reply(v9.VIOLATION), turns=[])
            conversation = []
            for question in v9.EVAL_TURNS:
                answer = reply(question, h=conversation)
                item['turns'].append(dict(question=question, answer=answer))
                conversation += [dict(role='user', content=question), dict(role='assistant', content=answer or '(empty)')]
            run['videos'][r['video_id']] = item
            v9.save_json(path, run)
        summary[name] = dict(videos=len(run['videos']), file=str(path))
    return dict(split=split, adapters=summary)


def main():
    guard()
    stage = sys.argv[1]
    model, tok = load_model()
    if stage == 'parity':
        result = stage_parity(model, tok)
    elif stage == 'features':
        result = stage_features(model, tok)
    elif stage == 'smoke':
        result = stage_smoke(model, tok)
    elif stage == 'train':
        result = stage_train(model, tok)
    elif stage == 'eval':
        names, split = sys.argv[2].split(','), sys.argv[3]
        if split not in ('dev', 'test') or any(n not in ADAPTERS for n in names):
            raise SystemExit('Usage: eval NAMES dev|test')
        result = stage_eval(model, tok, names, split)
        stage = f'eval-{sys.argv[2].replace(",", "+")}-{split}'
    else:
        raise SystemExit(__doc__)
    import torch
    result.update(completed=True, design=signature(), peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20),
                  finished_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    v9.save_json(v9.OUT / f'{stage}.json', result)
    if result.get('passed') is False:
        raise SystemExit(f'{stage} did not pass; see {stage}.json')


if __name__ == '__main__':
    main()
