#!/usr/bin/env python3
"""Measure image dependence and reference-history shortcuts before further training."""
import collections
import gc
import hashlib
import html
import json
import os
from contextlib import nullcontext

from finetune_sama_8b import ROOT, STORAGE, MODEL, rows, cache_path, prompt, progress, release_cache
from resume_work import GPU_UUID
from test_sama_videos import save_json, atomic

OUT = ROOT / 'diagnostics_v1'


def selected_rows():
    chosen=[];seen=set()
    for row in rows('validation'):
        if row['class_id'] not in seen:
            chosen.append(row);seen.add(row['class_id'])
        if len(chosen)==6:
            break
    for category in ['SDP-18','SDP-19']:
        row=next(row for row in rows('train') if row['class_id']==category)
        chosen.append(row)
    return chosen


def main():
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from run_sama import load_runtime,parse_args,clean_prediction
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:
        raise RuntimeError('This diagnosis requires GPU 1 only.')
    OUT.mkdir(exist_ok=True)
    release_cache((STORAGE/'features').glob('*.pt'))
    progress('Loading 8B for controlled grounding diagnosis')
    model,tokenizer=load_runtime(parse_args(['--model',str(MODEL),'--load-in-4bit','--max-new-tokens','80']))
    language=model.language_model;model.language_model=None
    for _,module in model.named_children():module.to('cpu')
    language.is_loaded_in_4bit=True
    language=PeftModel.from_pretrained(language,str(STORAGE/'adapter'),local_files_only=True)
    language.eval();language.config.use_cache=True
    gc.collect();torch.cuda.empty_cache()
    controls=selected_rows();results=[]

    def generate(row,turn,visual,history):
        prefix,_=prompt(model,tokenizer,row,turn,len(visual),history=history)
        ids=torch.tensor(prefix,device='cuda').unsqueeze(0)
        value=language.get_input_embeddings()(ids)
        value[ids==model.img_context_token_id]=visual.to('cuda',dtype=value.dtype)
        generated=language.generate(inputs_embeds=value,attention_mask=torch.ones_like(ids),generation_config=model.gen_config,
            bos_token_id=tokenizer.bos_token_id,stopping_criteria=model.stop_criteria,use_cache=True)
        return clean_prediction(tokenizer.decode(generated[0],skip_special_tokens=True))

    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for index,row in enumerate(controls):
            progress('Diagnosing visual dependence and conversation history',video_index=index+1,videos=len(controls),video_id=row['video_id'])
            donor=controls[(index+1)%len(controls)]
            cached=[torch.load(cache_path(row,t),map_location='cpu') for t in range(3)]
            donor_cached=[torch.load(cache_path(donor,t),map_location='cpu') for t in range(3)]
            real,wrong=cached[0]['visual'],donor_cached[0]['visual']
            if real.shape!=wrong.shape:
                wrong=F.interpolate(wrong.T.unsqueeze(0),size=len(real),mode='linear',align_corners=False)[0].T
            result=dict(video_id=row['video_id'],source_split=row['split'],class_id=row['class_id'],donor_video=donor['video_id'],
                reference_scene=row['messages'][1]['content'],reference_violation=row['messages'][5]['content'],conditions={})
            for name,visual in [('real_video',real),('zero_visual',torch.zeros_like(real)),('wrong_video',wrong)]:
                result['conditions']['scene_'+name]=generate(row,0,visual,[])
            free_history=[dict(role='user',content=cached[0]['question']),dict(role='assistant',content=result['conditions']['scene_real_video'])]
            involved=generate(row,1,cached[1]['visual'],free_history)
            free_history.extend([dict(role='user',content=cached[1]['question']),dict(role='assistant',content=involved)])
            result['conditions']['involved_free_history']=involved
            for name,history in [('no_history',[]),('reference_history',row['messages'][:4]),('generated_history',free_history)]:
                result['conditions']['class_real_'+name]=generate(row,2,cached[2]['visual'],history)
                result['conditions']['class_zero_'+name]=generate(row,2,torch.zeros_like(cached[2]['visual']),history)
            results.append(result);save_json(OUT/'results.json',results)
            del cached,donor_cached
    summary=dict(videos=len(results),validation_videos=sum(r['source_split']=='validation' for r in results),
        training_normal_controls=sum(r['source_split']=='train' for r in results),
        heldout_test_used=False,conditions=['real video','zero visual embeddings','wrong video','reference history','generated history','no history'],
        unchanged_scene_with_zero=sum(r['conditions']['scene_real_video']==r['conditions']['scene_zero_visual'] for r in results),
        unchanged_scene_with_wrong_video=sum(r['conditions']['scene_real_video']==r['conditions']['scene_wrong_video'] for r in results),
        unchanged_class_with_zero_no_history=sum(r['conditions']['class_real_no_history']==r['conditions']['class_zero_no_history'] for r in results),
        interpretation='Reference-history and training-source controls are diagnostic only; these are not independent accuracy scores.')
    save_json(OUT/'summary.json',summary)
    report=['<!doctype html><meta charset="utf-8"><title>SHAHEEN 8B grounding diagnosis</title>',
        '<style>body{font:15px system-ui;max-width:1200px;margin:30px auto;padding:0 20px}table{width:100%;border-collapse:collapse}td,th{border:1px solid #ddd;padding:12px;text-align:left}section{margin:20px 0;padding:18px;border:1px solid #ddd}p{line-height:1.7}</style>',
        '<h1>8B controlled grounding diagnosis</h1><p>Six validation clips and two training-source normal-driving controls. '
        'The inspected 17-video comparison set is excluded. Replacing visual embeddings with zero or another video probes image dependence; '
        'reference-history conditions intentionally provide annotation text as a diagnostic, not as evaluation.</p>']
    for row in results:
        report.append('<section><h2>'+html.escape(row['video_id'])+' — '+row['source_split']+'</h2><p><b>Reference:</b> '+html.escape(row['reference_scene'])+'</p><table>')
        for name,value in row['conditions'].items():report.append('<tr><th>'+html.escape(name)+'</th><td>'+html.escape(value)+'</td></tr>')
        report.append('</table></section>')
    atomic(OUT/'index.html','\n'.join(report))
    progress('Controlled grounding diagnosis complete',summary=summary)


if __name__=='__main__':main()
