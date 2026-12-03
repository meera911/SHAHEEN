#!/usr/bin/env python3
"""Compare base and adapted 8B on held-out, free-running four-turn conversations."""
import gc
import html
import hashlib
import json
import os
from pathlib import Path

from finetune_sama_8b import ROOT, STORAGE, MODEL, RECIPE, cache_path, prompt, rows, progress
from resume_work import GPU_UUID, SDP
from test_sama_videos import save_json, atomic


def main():
    import torch
    from peft import PeftModel
    from run_sama import load_runtime, parse_args, clean_prediction
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID or torch.cuda.device_count() != 1:
        raise ValueError('Evaluation requires physical GPU 1 only.')
    progress('Loading 8B adapter for held-out evaluation')
    model, tokenizer = load_runtime(parse_args(['--model',str(MODEL),'--load-in-4bit','--max-new-tokens','128']))
    language = model.language_model
    model.language_model = None
    for name, module in model.named_children():
        module.to('cpu')
    language.is_loaded_in_4bit = True
    language = PeftModel.from_pretrained(language, str(STORAGE/'adapter'), local_files_only=True)
    language.eval(); language.config.use_cache = True
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    completed = []
    for index, row in enumerate(rows('test'), 1):
        progress('Evaluating held-out multi-turn conversations', video_index=index, videos=len(rows('test')))
        result = dict(video_id=row['video_id'], source=row['video'], reference=row['messages'], base=[], adapted=[])
        for variant in ['base','adapted']:
            history = []
            context = language.disable_adapter() if variant == 'base' else __import__('contextlib').nullcontext()
            with context, torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                for turn in range(4):
                    item = torch.load(cache_path(row,turn),map_location='cpu')
                    prefix, _ = prompt(model,tokenizer,row,turn,len(item['visual']),history=history)
                    ids = torch.tensor(prefix,device='cuda').unsqueeze(0)
                    values = language.get_input_embeddings()(ids)
                    values[ids==model.img_context_token_id] = item['visual'].to('cuda',dtype=values.dtype)
                    generated = language.generate(inputs_embeds=values,attention_mask=torch.ones_like(ids),
                        generation_config=model.gen_config,bos_token_id=tokenizer.bos_token_id,
                        stopping_criteria=model.stop_criteria,use_cache=True)
                    answer = clean_prediction(tokenizer.decode(generated[0],skip_special_tokens=True))
                    if not answer.strip():
                        raise ValueError('An empty held-out answer was returned.')
                    result[variant].append(answer)
                    history.extend([dict(role='user',content=item['question']),dict(role='assistant',content=answer)])
                    del generated,values,ids
        completed.append(result)
        save_json(ROOT/'heldout_predictions.json',completed)
    training=json.loads((ROOT/'train_result.json').read_text())
    improved=training['validation_loss'] < training['initial_validation_loss']
    summary=dict(videos=len(completed),answers_per_model=4*len(completed),
        free_running_history=True,reference_answers_provided_to_model=False,
        validation_loss_improved=improved,validation_loss=training['validation_loss'],
        baseline_validation_loss=training['initial_validation_loss'],
        temporal_localization_trained=False,quality_validated=False,
        peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2),human_review_required=True)
    save_json(ROOT/'evaluation.json',summary)
    report=['<!doctype html><meta charset="utf-8"><title>SHAHEEN 8B adapter evaluation</title>',
        '<style>body{font:15px system-ui;max-width:1300px;margin:30px auto;padding:0 20px}article{display:grid;grid-template-columns:1fr 1fr 1fr;gap:20px;margin:20px 0}section{border:1px solid #ddd;padding:20px}p{line-height:1.7}@media(max-width:850px){article{grid-template-columns:1fr}}</style>',
        '<h1>SHAHEEN SAMA-8B held-out conversations</h1><p>Base and experimental language adapter. '
        'Generated answers, not reference answers, carry the conversation forward. '
        'No automatic accuracy claim. Temporal localization has not been trained. Penalties are retrieved separately.</p>']
    for item in completed:
        report.append('<section><h2>'+html.escape(item['video_id'])+'</h2>')
        for turn in range(4):
            report.append('<h3>'+html.escape(item['reference'][2*turn]['content'].replace('<video>\n',''))+'</h3><article>')
            for title, answer in [('Reference annotation',item['reference'][2*turn+1]['content']),('Base 8B',item['base'][turn]),('Adapted 8B',item['adapted'][turn])]:
                report.append('<div><b>'+title+'</b><p>'+html.escape(answer)+'</p></div>')
            report.append('</article>')
        report.append('</section>')
    atomic(ROOT/'evaluation.html','\n'.join(report))
    adapter_sha=hashlib.sha256((STORAGE/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
    review_path=ROOT/'quality_review.json'
    review=json.loads(review_path.read_text()) if review_path.exists() else {}
    approved=review.get('passed') is True and review.get('adapter_sha256')==adapter_sha
    release=dict(passed=bool(improved and len(completed)==17 and approved),
        technical_checks_passed=bool(improved and len(completed)==17),quality_review_passed=approved,
        adapter_sha256=adapter_sha,reason=None if approved else 'Adapter quality review is pending or failed; lower validation loss alone does not approve it.',
        model='SAMA-8B / SHAHEEN experimental adapter',
        adapter=str(STORAGE/'adapter'),recipe=RECIPE,
        revision=json.loads((MODEL/'weights_manifest.json').read_text())['revision'],
        evaluation=str(ROOT/'evaluation.json'),fine_tuned=True,experimental=True,
        temporal_localization_trained=False)
    save_json(ROOT/'adapter_release.json',release)


if __name__=='__main__':
    main()
