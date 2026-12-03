#!/usr/bin/env python3
"""Compare base/v3/v4 on development validation; never reuse the old 14-video test."""
import copy
import gc
import hashlib
import html
import json
import os
from contextlib import nullcontext
from types import SimpleNamespace

import finetune_sama_8b as engine
from finetune_8b_v4 import OUT,STORAGE,OLD_STORAGE,metrics
from finetune_8b_v3 import STORAGE as V3_STORAGE,category_processor
from finetune_8b_v2_pilot import build_item,category_menu
from resume_work import GPU_UUID,SDP
from test_sama_videos import save_json


def read(path):return json.loads(path.read_text())


def prepare_extra_clip(model,torch):
    """Encode the existing unboxed demonstration without supplying a reference category."""
    import numpy as np
    from run_sama import read_frames
    report=SDP/'reports/shaheen/unboxed_video_result.json'
    if not report.is_file():return None
    info=read(report);source=info['source']
    with open(source,'rb') as stream:source_hash=hashlib.sha256(stream.read()).hexdigest()
    if source_hash!=info['source_sha256']:raise ValueError('Unboxed source changed.')
    questions=['What happens in this video?','Which vehicle or road user is involved in that behavior?',
        'Which traffic violation, if any, occurs?','Which part of the road does the vehicle use?']
    folder=STORAGE/'qualitative_features';folder.mkdir(exist_ok=True)
    row=dict(id='qualitative_unboxed_15_4',video_id='15.4',source_video_sha256=info['source_sha256'],
        class_id=None,_feature_root=str(folder),messages=[message for question in questions
            for message in [dict(role='user',content=question),dict(role='assistant',content='')]])
    paths=[folder/(row['id']+f'.turn{turn}.pt') for turn in range(4)]
    if not all(path.exists() for path in paths):
        indices=np.linspace(0,info['source_frames']-1,32).round().astype(int).tolist();images=read_frames(source,indices)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            pixels=torch.stack([model.transformer(image) for image in images]).to('cuda',dtype=torch.float16)
            features=torch.cat([model.extract_feature(batch) for batch in pixels.split(2)],dim=0)
            dense=np.linspace(0,len(images)-1,5).round().astype(int).tolist()
            for turn,question in enumerate(questions):
                temporal=model.spatial_temporal_token_generation(features,[[question]],[len(images)],None,None,None,None,None)
                visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
                temporary=paths[turn].with_suffix('.partial')
                torch.save(dict(visual=visual.cpu().half(),recipe=engine.RECIPE,source_sha256=info['source_sha256'],question=question),temporary)
                temporary.replace(paths[turn]);engine.release_cache([paths[turn]])
            del pixels,features,temporal,visual
        del images;gc.collect();torch.cuda.empty_cache()
    return row


def main():
    import torch
    from peft import PeftModel
    from run_sama import load_runtime,parse_args,clean_prediction
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:raise ValueError('Physical GPU 1 only.')
    torch.set_num_threads(2);engine.ROOT=OUT
    root=OUT/'development_evaluation';root.mkdir(exist_ok=True)
    signature=dict(v4_sha256=hashlib.sha256((STORAGE/'adapter/adapter_model.safetensors').read_bytes()).hexdigest(),
        v3_sha256=hashlib.sha256((V3_STORAGE/'adapter/adapter_model.safetensors').read_bytes()).hexdigest(),
        validation_sha256=hashlib.sha256((OUT/'validation.jsonl').read_bytes()).hexdigest())
    extra_report=SDP/'reports/shaheen/unboxed_video_result.json'
    if extra_report.is_file():signature['unboxed_source_sha256']=read(extra_report)['source_sha256']
    if (root/'signature.json').exists() and read(root/'signature.json')!=signature:raise ValueError('Evaluation inputs changed.')
    save_json(root/'signature.json',signature)
    rows=[json.loads(line) for line in (OUT/'validation.jsonl').read_text().splitlines()]
    engine.progress('Loading base and v3/v4 adapters for matched development comparison')
    engine.release_cache((OLD_STORAGE/'features').glob('*.pt'))
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','96']))
    extra=prepare_extra_clip(model,torch)
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    context_token=model.img_context_token_id;language=model.language_model;model.language_model=None
    for _,module in model.named_children():module.to('cpu')
    del model;gc.collect();torch.cuda.empty_cache()
    language.is_loaded_in_4bit=True
    language=PeftModel.from_pretrained(language,str(STORAGE/'adapter'),adapter_name='v4',local_files_only=True).eval()
    language.load_adapter(str(V3_STORAGE/'adapter'),adapter_name='v3',is_trainable=False,local_files_only=True)
    language.config.use_cache=True;torch.cuda.reset_peak_memory_stats()
    menu=category_menu();eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    valid=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
    def generate(row,turn,variant,history=None,constrained=False):
        from pathlib import Path
        feature_root=Path(row['_feature_root']) if row.get('_feature_root') else OLD_STORAGE/'features'
        cached=torch.load(feature_root/(row['id']+f'.turn{turn}.pt'),map_location='cpu')
        if (cached['recipe']!=engine.RECIPE or cached['source_sha256']!=row['source_video_sha256'] or
                cached['question']!=row['messages'][2*turn]['content'].replace('<video>\n','')):raise ValueError('Stale evaluation cache.')
        prompt_row=copy.deepcopy(row)
        # The placeholder answer is removed before generation and is never an input or a reference label.
        if prompt_row['class_id'] is None:prompt_row['class_id']='SDP-01'
        for message in prompt_row['messages']:
            if message['role']=='assistant':message['content']=''
        data=build_item(metadata,tokenizer,prompt_row,-1 if constrained else turn,cached['visual'],menu,history_override=history or [])
        n=data['prefix_length'];data['input_ids']=data['input_ids'][:n];data['labels']=data['labels'][:n]
        if variant!='base':language.set_adapter(variant)
        context=language.disable_adapter() if variant=='base' else nullcontext()
        with context,torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            values,_=engine.embeddings(language,data,context_token)
            kwargs=dict(max_new_tokens=max(map(len,valid))+2 if constrained else min(96,2048-n),do_sample=False,use_cache=True,
                bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
            if constrained:kwargs['logits_processor']=[category_processor(valid,tokenizer.bos_token_id,eos)]
            generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),**kwargs)
            answer=clean_prediction(tokenizer.decode(generated[0],skip_special_tokens=True).strip())
        if constrained and answer not in {f'SDP-{i:02d}' for i in range(1,21)}:raise ValueError('Invalid category.')
        return answer
    classifications=[]
    for index,row in enumerate(rows,1):
        engine.progress('Comparing development category predictions',video_index=index,videos=len(rows))
        path=root/(row['id']+'.classification.json')
        if path.exists():result=read(path)
        else:
            result=dict(video_id=row['video_id'],reference=row['class_id'])
            for variant in ['base','v3','v4']:result[variant]=generate(row,2,variant,constrained=True)
            save_json(path,result)
        classifications.append(result)
    selected=[row for row in rows if int(row['class_id'][-2:])>=18]
    selected+=[row for row in rows if row['class_id'] in {'SDP-01','SDP-04','SDP-05','SDP-07'}]
    conversations=[]
    for index,row in enumerate(selected,1):
        for variant in ['v3','v4']:
            engine.progress('Comparing generated-history development conversations',video_index=index,videos=len(selected),variant=variant)
            path=root/(row['id']+'.'+variant+'.conversation.json')
            if path.exists():result=read(path)
            else:
                history=[];turns=[]
                for turn in range(4):
                    question=row['messages'][2*turn]['content'].replace('<video>\n','')
                    answer=generate(row,turn,variant,history=history)
                    turns.append(dict(question=question,answer=answer))
                    history.extend([dict(role='user',content=question),dict(role='assistant',content=answer)])
                result=dict(video_id=row['video_id'],reference_category=row['class_id'],variant=variant,turns=turns,
                    generated_history=True,reference_answers_supplied=False)
                save_json(path,result)
            conversations.append(result)
    comparison={variant:metrics([dict(video_id=row['video_id'],reference=row['reference'],predicted=row[variant]) for row in classifications])
        for variant in ['base','v3','v4']}
    extra_results=[]
    if extra:
        for variant in ['v3','v4']:
            path=root/('unboxed_15_4.'+variant+'.json')
            if path.exists():entry=read(path)
            else:
                engine.progress('Qualitative comparison on the unboxed clip',variant=variant)
                history=[];turns=[]
                for turn in range(4):
                    question=extra['messages'][turn*2]['content'];answer=generate(extra,turn,variant,history=history)
                    turns.append(dict(question=question,answer=answer));history.extend([dict(role='user',content=question),dict(role='assistant',content=answer)])
                entry=dict(video_id='15.4',variant=variant,turns=turns,reference_category=None,
                    quantitative_accuracy_available=False,reference_answers_supplied=False,generated_history=True)
                save_json(path,entry)
            extra_results.append(entry)
    result=dict(technical_checks_passed=True,scope='Reused development validation; not independent test accuracy',
        **signature,comparison=comparison,conversation_videos=len(selected),answers_per_variant=len(selected)*4,
        reference_answers_provided=False,generated_history=True,old_14_video_test_used=False,
        output_format_constrained=True,temporal_localization_trained=False,human_verified_ground_truth=False,
        additional_unboxed_clip_qualitative_only=bool(extra),
        normal_use_approved=False,quality_review_required=True,peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2),
        limitations=['Supplied category labels and AI-assisted training observations are provisional.',
            'Only two normal validation videos; these counts do not establish a stable false-positive rate.',
            'Validation was used for checkpoint selection and earlier experiments.',
            'Fresh independently reviewed videos are still required for a reliability claim.'])
    save_json(OUT/'evaluation.json',result)
    save_json(OUT/'quality_review.json',dict(passed=False,normal_use_approved=False,adapter_sha256=signature['v4_sha256'],
        reason='Development evaluation only. Review conversational grounding and evaluate new independently annotated footage before normal use.'))
    esc=lambda value:html.escape(str(value))
    page='<!doctype html><meta charset="utf-8"><title>SHAHEEN 8B v4 development experiment</title><style>body{font:16px system-ui;max-width:1150px;margin:35px auto;padding:20px}td,th{border:1px solid #ddd;padding:12px;text-align:left}table{border-collapse:collapse;width:100%}aside{background:#fff1cb;padding:18px}section{margin:25px 0;border:1px solid #ddd;padding:18px}p{white-space:pre-wrap;line-height:1.5}</style><h1>SAMA-8B v4 development experiment</h1><aside>Provisional experiment. Reused validation is not independent test accuracy. No production model has been approved or replaced. Exact event timing remains untrained. Category-ID scores do not measure conversational accuracy: open-ended chat can still assert unsupported violations, including on clips labeled normal.</aside><table><tr><th>Model</th><th>All supplied categories</th><th>Visible-category subset</th><th>Normal clips incorrectly flagged</th></tr>'
    for variant,measure in comparison.items():
        page+='<tr>'+''.join('<td>'+esc(value)+'</td>' for value in [variant,f'{measure["correct"]}/{measure["videos"]}',
            f'{measure["visible_category_correct"]}/{measure["visible_category_videos"]}',f'{measure["normal_false_positives"]}/{measure["normal_videos"]}'])+'</tr>'
    page+='</table><h2>Generated-history conversations</h2>'
    for row in selected:
        page+='<section><h2>'+esc(row['video_id'])+' · '+esc(row['class_id'])+'</h2>'
        contact=''.join(row['video_id'].split())+'.jpg'
        if (root/'frames'/contact).is_file():
            page+='<p>Sampled source frames; not exact event boundaries.</p><img src="development_evaluation/frames/'+esc(contact)+'" alt="Sampled source frames" style="max-width:100%">'
        for turn in range(4):
            page+='<h3>'+esc(row['messages'][2*turn]['content'].replace('<video>\n',''))+'</h3>'
            for variant in ['v3','v4']:
                conversation=next(c for c in conversations if c['video_id']==row['video_id'] and c['variant']==variant)
                page+='<p><b>'+variant+': </b>'+esc(conversation['turns'][turn]['answer'])+'</p>'
        page+='</section>'
    page+='<h2>Limits</h2><ul>'+''.join('<li>'+esc(line)+'</li>' for line in result['limitations'])+'</ul>'
    if extra_results:
        page+='<h2>Unboxed clip 15.4: qualitative comparison only</h2><p>No reference category is supplied and no accuracy score is calculated. <a href="'+esc(read(SDP/'reports/shaheen/unboxed_video_result.json')['url'])+'">Open actual footage and native masks in SHAHEEN</a></p>'
        for entry in extra_results:
            page+='<section><h3>'+esc(entry['variant'])+'</h3>'+''.join('<p><b>'+esc(turn['question'])+'</b><br>'+esc(turn['answer'])+'</p>' for turn in entry['turns'])+'</section>'
    (OUT/'evaluation.html').write_text(page);engine.progress('V4 development evaluation complete',comparison=comparison)
    print(json.dumps({key:{k:v for k,v in values.items() if k!='predictions'} for key,values in comparison.items()},indent=2))
    previous= comparison['v3'];candidate=comparison['v4']
    if (candidate['correct']>=previous['correct'] and candidate['normal_false_positives']<=previous['normal_false_positives']
            and candidate['score']>previous['score'] and candidate['distinct_predictions']>=3):
        metadata=json.loads((STORAGE/'adapter/training_metadata.json').read_text())
        release=dict(passed=False,technical_checks_passed=True,quality_review_passed=False,runtime_smoke_passed=False,
            adapter=str(STORAGE/'adapter'),adapter_sha256=signature['v4_sha256'],revision=metadata['revision'],recipe=engine.RECIPE,
            experimental=True,fine_tuned=True,temporal_localization_trained=False,evaluation=str(OUT/'evaluation.json'),
            evaluation_scope='development_validation',metrics={name:{key:value for key,value in measure.items() if key!='predictions'}
                for name,measure in [('base',comparison['base']),('adapted',candidate)]},
            reason=f'Research only: {candidate["correct"]}/15 development category matches, '
                f'{candidate["normal_false_positives"]}/2 normal clips flagged. Validation was used for selection; '
                'open-ended chat can still assert unsupported violations. Independent reliability is not approved.')
        save_json(OUT/'adapter_release.json',release)
        # The controller waits for this process to exit before starting the runtime test.
        # CUDA driver handles can survive exec; use separate completed processes.


if __name__=='__main__':main()
