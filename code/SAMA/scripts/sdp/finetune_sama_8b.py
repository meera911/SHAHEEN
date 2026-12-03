#!/usr/bin/env python3
"""Single-GPU 8B language-adapter training using frozen native SAMA visual tokens."""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

from resume_work import GPU_UUID, SDP
from test_sama_videos import save_json

ROOT = SDP / 'SDP-sama/multiturn_8b'
STORAGE = Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN')
MODEL = SDP / '.checkpoints/SAMA_8B'
RECIPE = 'native-question-conditioned-visual-tokens-v1-32frames-dense5'


def rows(split):
    return [json.loads(line) for line in (ROOT / (split + '.jsonl')).read_text().splitlines() if line.strip()]


def progress(stage, **values):
    record = dict(stage=stage, updated_at=time.time(), **values)
    save_json(ROOT / 'worker_progress.json', record)
    with (ROOT/'training_history.jsonl').open('a') as log:
        log.write(json.dumps(record)+'\n')


def cache_path(row, turn):
    return STORAGE / 'features' / (row['id'] + f'.turn{turn}.pt')


def prompt(model, tokenizer, row, turn, visual_count, history=None):
    """Mirror SHAHEEN inference: prior text turns followed by current visual context."""
    history = row['messages'][:2*turn] if history is None else history
    suffix_ids = tokenizer.encode(row['messages'][2*turn+1]['content'] + model.template.get('SUFFIX', ''), add_special_tokens=False)
    question = row['messages'][2*turn]['content'].replace('<video>\n', '')
    dense = 5 * model.patch_token
    context = ('<img>' + '<IMG_CONTEXT>' * model.patch_token + '</img>\n') * 5
    context += '<IMG_CONTEXT>' * (visual_count - dense) + '\n'
    while True:
        past = ''
        for message in history:
            if message['role'] == 'user':
                past += model.template['INSTRUCTION'].format(input=message['content'].replace('<video>\n', ''), round=1, bot_name=model.bot_name)
            else:
                past += message['content'] + model.template.get('SUFFIX', '') + model.template.get('SEP', '\n')
        prefix = past + model.template['INSTRUCTION'].format(input=context + question, round=1, bot_name=model.bot_name)
        prefix_ids = tokenizer.encode(prefix)
        if len(prefix_ids) + max(len(suffix_ids),128) <= 2048:
            return prefix_ids, suffix_ids
        if not history:
            raise ValueError('The current question exceeds the tested context budget: ' + row['id'])
        history = history[2:]



def prepare_cache(model, tokenizer, records):
    import torch
    import numpy as np
    from run_sama import read_frames
    (STORAGE / 'features').mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for number, row in enumerate(records, 1):
            if all(cache_path(row, t).exists() for t in range(4)):
                continue
            progress('Caching frozen visual features', video=row['video_id'], video_index=number, videos=len(records))
            digest = hashlib.sha256()
            with Path(row['video']).open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
            if digest.hexdigest() != row['source_video_sha256']:
                raise ValueError('Source video changed after split preparation: ' + row['video_id'])
            indices = sorted(set(np.linspace(0, row['frame_count']-1, 32).round().astype(int).tolist()))
            images = read_frames(row['video'], indices)
            pixels = torch.stack([model.transformer(image) for image in images]).to('cuda', dtype=torch.float16)
            features = torch.cat([model.extract_feature(batch) for batch in pixels.split(2)], dim=0)
            dense = np.linspace(0, len(images)-1, 5).round().astype(int).tolist()
            for turn in range(4):
                path = cache_path(row, turn)
                if path.exists():
                    continue
                question = row['messages'][2*turn]['content'].replace('<video>\n', '')
                temporal = model.spatial_temporal_token_generation(features, [[question]], [len(images)], None, None, None, None, None)
                visual = torch.cat([features[dense].flatten(0, 1), temporal[0].reshape(-1, features.shape[-1])], dim=0)
                prefix, suffix = prompt(model, tokenizer, row, turn, len(visual))
                ids = torch.tensor(prefix + suffix, dtype=torch.long)
                labels = ids.clone(); labels[:len(prefix)] = -100
                assert int((ids == model.img_context_token_id).sum()) == len(visual)
                temporary = path.with_suffix('.partial')
                torch.save(dict(input_ids=ids, labels=labels, prefix_length=len(prefix),
                    visual=visual.detach().to('cpu', dtype=torch.float16), recipe=RECIPE,
                    source_sha256=row['source_video_sha256'], question=question), temporary)
                temporary.replace(path)
                release_cache([path])
                del temporal, visual
            del pixels, features, images
            gc.collect(); torch.cuda.empty_cache()


def release_cache(paths):
    """Release our own clean feature pages between stages; preserve every cached file."""
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)


def save_adapter(language, destination):
    import tempfile
    folder=Path(tempfile.mkdtemp(prefix='.adapter-',dir=destination.parent))
    language.save_pretrained(folder,safe_serialization=True)
    destination.mkdir(exist_ok=True)
    for path in folder.iterdir():
        target=destination/path.name
        os.replace(path,target)
        release_cache([target])
    folder.rmdir()


def language_only(model, target_modules=None):
    """Release the frozen segmentation, vision and Q-former modules before backward passes."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    language = model.language_model
    model.language_model = None
    for name, module in model.named_children():
        module.to('cpu')
    language.is_loaded_in_4bit = True
    language = prepare_model_for_kbit_training(language, gradient_checkpointing_kwargs={'use_reentrant': False})
    # The frozen input embedding does not need the large FP32 copy made by PEFT.
    language.get_input_embeddings().to(dtype=torch.float16)
    language.config.use_cache = False
    adapter = get_peft_model(language, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
        target_modules=target_modules or ['wqkv', 'wo'], task_type='CAUSAL_LM', bias='none'))
    return adapter


def embeddings(language, item, context_token):
    import torch
    ids = item['input_ids'].unsqueeze(0).to('cuda')
    with torch.no_grad():
        value = language.get_input_embeddings()(ids).detach()
        value[ids == context_token] = item['visual'].to('cuda', dtype=value.dtype)
    return value.requires_grad_(True), item['labels'].unsqueeze(0).to('cuda')


def load_example(row, turn):
    import torch
    return torch.load(cache_path(row, turn), map_location='cpu')


def training_examples(data):
    return [(row, turn) for row in data for turn in range(4)]


def validation_examples(data):
    return [(row, turn) for row in data for turn in range(4)]


quality_hook = None


def order_examples(examples, shuffle=True):
    ordered=list(examples)
    if shuffle:random.Random(20261130).shuffle(ordered)
    return ordered


def evaluate(language, examples, context_token):
    import torch
    language.eval()
    total = tokens = 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for row, turn in examples:
            item = load_example(row, turn)
            values, labels = embeddings(language, item, context_token)
            output = language(inputs_embeds=values, labels=labels, attention_mask=torch.ones(labels.shape, device='cuda'), use_cache=False)
            n = int((labels != -100).sum()); total += float(output.loss) * n; tokens += n
            del output, values, labels
    language.train()
    return total / tokens


def train(args, model, tokenizer, training, validation):
    import torch
    context_token = model.img_context_token_id
    template = dict(template=model.template, patch_token=model.patch_token, bot_name=model.bot_name)
    language = language_only(model)
    del model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    trainable = [p for p in language.parameters() if p.requires_grad]
    assert trainable and all('lora_' in name for name, p in language.named_parameters() if p.requires_grad)
    examples = order_examples(training_examples(training),getattr(args,'shuffle_examples',True))
    val_examples = validation_examples(validation)
    learning_rate=getattr(args,'learning_rate',1e-4)
    eval_every=getattr(args,'eval_every',20)
    checkpoint_every=getattr(args,'checkpoint_every',5)
    patience=getattr(args,'early_stopping_patience',0)
    if learning_rate<=0 or eval_every<1 or checkpoint_every<1:raise ValueError('Invalid training schedule.')
    resume_path=STORAGE/'checkpoints/resume.json'
    resume=json.loads(resume_path.read_text()) if args.stage=='train' and resume_path.exists() else {}
    baseline=resume.get('baseline_validation_loss')
    if baseline is None:
        baseline = evaluate(language, val_examples, context_token)
    baseline_quality=resume.get('baseline_quality')
    if quality_hook and baseline_quality is None:
        baseline_quality=quality_hook(language,val_examples,context_token,0)
    progress('Training language adapters', phase=args.stage, optimizer_step=0, baseline_validation_loss=baseline,
        trainable_parameters=sum(p.numel() for p in trainable))
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=.01)
    scaler = torch.cuda.amp.GradScaler(init_scale=16.0, growth_interval=1000)
    accumulation = getattr(args,'accumulation',None) or (2 if args.stage == 'pilot' else 4)
    max_steps = getattr(args,'max_steps',None) or (4 if args.stage == 'pilot' else math.ceil(len(examples)/accumulation))
    output = STORAGE / ('pilot_adapter' if args.stage == 'pilot' else 'adapter')
    output.mkdir(parents=True, exist_ok=True)
    first_name, first_parameter = next((n, p) for n, p in language.named_parameters() if p.requires_grad and 'lora_B' in n)
    before = first_parameter.detach().clone()
    losses = []; optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()
    best = resume.get('best_validation_loss',baseline)
    best_quality=resume.get('best_quality',baseline_quality)
    start_step=resume.get('optimizer_step',0)
    checks_without_gain=resume.get('checks_without_quality_gain',0)
    completed_steps=start_step;stop_early=False
    if resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        folder=Path(resume['checkpoint'])
        set_peft_model_state_dict(language,load_file(str(folder/'adapter_model.safetensors')))
        state=torch.load(folder/'optimizer.pt',map_location='cpu')
        optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        progress('Resuming adapter checkpoint',optimizer_step=start_step,optimizer_steps=max_steps)
    for step in range(start_step,max_steps):
        optimizer.param_groups[0]['lr'] = learning_rate * min(1, (step+1)/max(1, max_steps*.05)) * .5 * (1 + math.cos(math.pi*step/max_steps))
        for attempt in range(12):
            optimizer.zero_grad(set_to_none=True)
            for micro in range(accumulation):
                row, turn = examples[(step*accumulation+micro) % len(examples)]
                item = load_example(row, turn)
                language.train()
                values, labels = embeddings(language, item, context_token)
                with torch.autocast('cuda', dtype=torch.float16):
                    result = language(inputs_embeds=values, labels=labels, attention_mask=torch.ones(labels.shape, device='cuda'), use_cache=False)
                    loss = result.loss / accumulation
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss; adapter training stopped.')
                losses.append(float(result.loss.detach())); scaler.scale(loss).backward()
                del result, loss, values, labels
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=False)
            if torch.isfinite(norm):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                break
            scaler.step(optimizer)  # GradScaler skips this update because unscale detected overflow.
            scaler.update(); optimizer.zero_grad(set_to_none=True)
            progress('Reducing FP16 loss scale after overflow', optimizer_step=step, attempt=attempt+1,
                loss_scale=scaler.get_scale(), peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2))
        else:
            raise ValueError('Gradients remain non-finite after reducing the loss scale; no unsafe update was applied.')
        progress('Training language adapters', phase=args.stage, optimizer_step=step+1, optimizer_steps=max_steps,
            training_loss=losses[-1], gradient_norm=float(norm), peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2),
            elapsed_seconds=round(time.monotonic()-started), baseline_validation_loss=baseline)
        completed_steps=step+1
        if (step+1) % eval_every == 0 or step+1 == max_steps:
            validation_loss = evaluate(language, val_examples, context_token)
            quality=quality_hook(language,val_examples,context_token,step+1) if quality_hook else None
            improves = (quality['score']>best_quality['score'] or (quality['score']==best_quality['score'] and validation_loss<best)) if quality else validation_loss<best
            if quality:
                checks_without_gain=0 if quality['score']>best_quality['score'] else checks_without_gain+1
                stop_early=bool(patience and checks_without_gain>=patience and step+1<max_steps)
            if improves or not (output/'adapter_config.json').exists():
                best = validation_loss; best_quality=quality; save_adapter(language,output)
                save_json(output/'training_metadata.json', dict(base='Sunye2311/SAMA_8B', recipe=RECIPE,
                    revision=json.loads((MODEL/'weights_manifest.json').read_text())['revision'],
                    optimizer_step=step+1, validation_loss=validation_loss, baseline_validation_loss=baseline,
                    trainable_parameters=sum(p.numel() for p in trainable), visual_and_mask_modules_frozen=True,
                    training_source=str(ROOT/'data_summary.json'), template=template,validation_quality=quality))
        if args.stage=='train' and ((step+1)%checkpoint_every==0 or step+1==max_steps or stop_early):
            folder=STORAGE/'checkpoints'/('step-'+str(step+1).zfill(6))
            folder.parent.mkdir(exist_ok=True)
            save_adapter(language,folder)
            temporary=folder/'optimizer.partial'
            torch.save(dict(optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),temporary)
            temporary.replace(folder/'optimizer.pt');release_cache([folder/'optimizer.pt'])
            save_json(resume_path,dict(checkpoint=str(folder),optimizer_step=step+1,
                baseline_validation_loss=baseline,best_validation_loss=best,recipe=RECIPE,
                baseline_quality=baseline_quality,best_quality=best_quality,checks_without_quality_gain=checks_without_gain))
        if stop_early:break
    change = float((first_parameter.detach()-before).abs().sum())
    assert change > 0, 'No adapter weights changed.'
    summary = dict(stage=args.stage, passed=True, optimizer_steps=completed_steps,planned_optimizer_steps=max_steps,
        stopped_early=stop_early,learning_rate=learning_rate,adapter=str(output),
        initial_validation_loss=baseline, validation_loss=best, weight_change_l1=change,
        peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2), seconds=round(time.monotonic()-started),
        human_review_required=True, trained_for_temporal_localization=False,baseline_quality=baseline_quality,validation_quality=best_quality)
    save_json(ROOT/(args.stage+'_result.json'), summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['pilot', 'cache', 'train'], required=True)
    args = parser.parse_args()
    import torch
    from run_sama import load_runtime, parse_args
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID or torch.cuda.device_count() != 1:
        raise ValueError('Only physical GPU 1 may be visible.')
    random.seed(20261130); torch.manual_seed(20261130)
    training, validation = rows('train'), rows('validation')
    if args.stage == 'pilot':
        training, validation = training[:2], validation[:2]
    if args.stage=='train':
        progress('Releasing prepared feature-file cache before model load')
        release_cache((STORAGE/'features').glob('*.pt'))
    progress('Loading SAMA-8B for '+args.stage)
    model, tokenizer = load_runtime(parse_args(['--model',str(MODEL),'--load-in-4bit','--max-new-tokens','128']))
    if args.stage in ['pilot', 'cache']:
        prepare_cache(model, tokenizer, training+validation+(rows('test')+rows('development') if args.stage=='cache' else []))
    if args.stage != 'cache':
        train(args, model, tokenizer, training, validation)
    else:
        save_json(ROOT/'cache_result.json', dict(passed=True, recipe=RECIPE, videos=171))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        import torch
        progress('Failed', error=str(exc), peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2) if torch.cuda.is_initialized() else None)
        raise
