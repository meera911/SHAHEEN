#!/usr/bin/env python3
"""Frozen base/V6 comparison: whole video versus three overlapping windows."""
import argparse
import bisect
from collections import Counter
from contextlib import nullcontext
import copy
import gc
import html
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from resume_work import SDP, GPU_UUID
from prepare_8b_v6 import digest, read
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/windowed_8b_v1'
STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_WINDOW_V1')
GROUND=SDP/'SDP-sama/temporal_groundtruth_v1'
ADAPTER=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V6/adapter')
QUESTIONS=('What happens in this video?', 'Which vehicle or road user is involved in that behavior?',
           'Which traffic violation, if any, occurs?')
QUALITATIVE={'1.4','5.1','8.21','18.1','19.4','1.6'}
VIEWS=('whole','window_0','window_1','window_2')
VARIANTS=('base','v6')


def uniform(first,last,count=32):
    if type(first) is not int or type(last) is not int or not 0<=first<=last:raise ValueError('Invalid frame range.')
    if type(count) is not int or count<2:raise ValueError('At least two samples are required.')
    return sorted(set(round(first+i*(last-first)/(count-1)) for i in range(count)))


def window_plan(times,duration):
    if not times or not math.isfinite(duration) or duration<=0:raise ValueError('Invalid input timeline.')
    if any(not math.isfinite(t) for t in times) or any(a>b for a,b in zip(times,times[1:])):
        raise ValueError('Frame times must be finite and ordered.')
    intervals=[(0.,duration)]+[(duration*i/4,duration*(i+2)/4) for i in range(3)]
    result=[]
    for name,(a,b) in zip(VIEWS,intervals):
        first=min(len(times)-1,bisect.bisect_left(times,a))
        last=min(len(times)-1,max(first,bisect.bisect_left(times,b)-1))
        indices=uniform(first,last)
        result.append(dict(name=name,input_interval_seconds=[a,b],indices=indices,
            sampled_frame_seconds=[times[i] for i in indices]))
    return result


def inference_row(case_id):
    # Dummy class is only a discarded target. Never receive a reference row.
    return dict(id=case_id,class_id='SDP-01',messages=[m for question in QUESTIONS for m in
        (dict(role='user',content=question),dict(role='assistant',content=''))])


def vote_windows(predictions):
    values=[predictions[name] for name in VIEWS[1:]]
    if any(v not in {f'SDP-{i:02d}' for i in range(1,21)} for v in values):raise ValueError('Invalid predicted category.')
    counts=Counter(values);maximum=max(counts.values())
    # Prespecified central-window tie break; no labels or whole-video output.
    winner=next((v for v,n in counts.items() if n==maximum),None) if maximum>=2 else values[1]
    selected=next((name for name in ('window_1','window_0','window_2') if predictions[name]==winner))
    return dict(category=winner,selected_view=selected,votes=dict(counts),tied=maximum==1)


def prepare():
    sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
    from models import model_status
    if not model_status('sama-8b')['ready'] or not model_status('sama-8b-shaheen-v6')['testable']:
        raise ValueError('Both pinned base and V6 runtimes must be available.')
    rows=[json.loads(s) for s in (GROUND/'validation.jsonl').read_text().splitlines()]
    training=[json.loads(s) for s in (GROUND/'train.jsonl').read_text().splitlines()]
    rows+=[next(r for r in training if r['video_id']=='1.6')]
    references=read(GROUND/'interface_reference.json');lookup={r['video_id']:r for r in references['records'].values()}
    cases=[];scores={}
    for i,row in enumerate(rows):
        key=f'case_{i:02d}';ref=lookup[row['video_id']]
        if digest(row['video'])!=row['source_video_sha256']:raise ValueError('Source video changed.')
        cases.append(dict(case_id=key,source=row['video'],source_sha256=row['source_video_sha256'],
            views=window_plan(ref['frame_timestamps'],ref['source_duration_seconds']),
            qualitative=row['video_id'] in QUALITATIVE))
        scores[key]=dict(video_id=row['video_id'],scope='validation' if i<15 else 'training_case_study',
            category=row['class_id'],has_violation=row['has_violation'],interval=row['bounded_interval_seconds'])
    inputs=[GROUND/'validation.jsonl',GROUND/'train.jsonl',GROUND/'interface_reference.json',
        ADAPTER/'adapter_model.safetensors',ADAPTER/'adapter_config.json',
        SDP/'.checkpoints/SAMA_8B/weights_manifest.json',Path(__file__),
        Path(__file__).with_name('finetune_8b_v2_pilot.py'),Path(__file__).with_name('finetune_8b_v3.py'),
        Path(__file__).with_name('run_sama.py')]
    manifest=dict(schema='sama-window-comparison-v1',cases=cases,variants=list(VARIANTS),questions=list(QUESTIONS),
        views=list(VIEWS),input_sha256={str(p):digest(p) for p in inputs},
        aggregation='Majority of three window categories; all-distinct tie uses central window. Dialogue view is central-most supporting winner.',
        window_design='Three half-duration windows at starts 0, 1/4, 1/2 of source duration; no event-guided selection.',
        qualitative_selection='Five previously difficult validation cases plus user training-source demonstration; not a population accuracy sample.',
        reference_inputs_to_model=False,fresh_language_generation=True,generated_dialogue_history=True,
        training_performed=False,test_used=False,development_used=False,production_approved=False,
        max_prefix_tokens=1888,max_new_tokens=80,
        expected_category_generations=len(cases)*4*2,
        expected_dialogue_replies=sum(c['qualitative'] for c in cases)*2*2*2,
        scope='Reused 15-video development validation, with separate training-source illustration; no independent accuracy claim.')
    OUT.mkdir(exist_ok=True);STORAGE.mkdir(exist_ok=True,parents=True)
    for name,value in [('manifest.json',manifest),('references.json',scores)]:
        path=OUT/name
        if path.exists() and read(path)!=value:raise ValueError('Experiment inputs changed; use a new version.')
        save_json(path,value)
    print(json.dumps(dict(ready=True,cases=len(cases),classification_generations=manifest['expected_category_generations'],
        dialogue_replies=manifest['expected_dialogue_replies'],gpu_used=False)))


def preflight(root=OUT):
    manifest=read(root/'manifest.json')
    if manifest['schema']!='sama-window-comparison-v1' or manifest['reference_inputs_to_model']:
        raise ValueError('Invalid inference manifest.')
    for path,expected in manifest['input_sha256'].items():
        if digest(path)!=expected:raise ValueError('Experiment input changed: '+path)
    for case in manifest['cases']:
        if set(case)!={'case_id','source','source_sha256','views','qualitative'}:raise ValueError('Unapproved inference field.')
        if digest(case['source'])!=case['source_sha256']:raise ValueError('Video changed.')
    return manifest


def feature_path(case_id,view,turn):return STORAGE/'features'/f'{case_id}.{view}.turn{turn}.pt'


def gpu_stage(stage):
    manifest=preflight();signature=digest(OUT/'manifest.json')
    if os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()):raise ValueError('Use guarded --window-comparison.')
    from run_8b_finetuning import fans_ready
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or not fans_ready():raise ValueError('GPU 1 and full fan targets required.')
    import torch
    import finetune_sama_8b as engine
    from run_sama import load_runtime,parse_args,read_frames,clean_prediction
    from finetune_8b_v2_pilot import build_item,category_menu
    from finetune_8b_v3 import category_processor
    if torch.cuda.device_count()!=1:raise ValueError('Physical GPU 1 only.')
    torch.set_num_threads(2);torch.manual_seed(20261202);engine.ROOT=OUT
    (STORAGE/'features').mkdir(exist_ok=True);engine.release_cache((STORAGE/'features').glob('*.pt'))
    engine.progress('Loading fixed SAMA-8B for window '+stage)
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','80']))
    if stage=='cache':
        torch.cuda.reset_peak_memory_stats();total=0
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            for number,case in enumerate(manifest['cases'],1):
                pending=[(view,turn) for view in case['views'] for turn in ([0,2] if case['qualitative'] else [2])
                    if not feature_path(case['case_id'],view['name'],turn).exists()]
                if not pending:continue
                union=sorted({i for view,_ in pending for i in view['indices']})
                images=dict(zip(union,read_frames(case['source'],union)))
                for view in case['views']:
                    turns=[t for v,t in pending if v['name']==view['name']]
                    if not turns:continue
                    engine.progress('Caching label-free window views',video_index=number,videos=len(manifest['cases']),view=view['name'])
                    pixels=torch.stack([model.transformer(images[i]) for i in view['indices']]).to('cuda',dtype=torch.float16)
                    features=torch.cat([model.extract_feature(b) for b in pixels.split(2)],dim=0)
                    dense=uniform(0,len(view['indices'])-1,5)
                    if len(dense)<5:dense=[round(i*(len(view['indices'])-1)/4) for i in range(5)]
                    for turn in turns:
                        question=QUESTIONS[turn]
                        temporal=model.spatial_temporal_token_generation(features,[[question]],[len(view['indices'])],None,None,None,None,None)
                        visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
                        path=feature_path(case['case_id'],view['name'],turn);temp=path.with_suffix('.partial')
                        torch.save(dict(visual=visual.cpu().half(),manifest_sha256=signature,indices=view['indices'],
                            source_sha256=case['source_sha256'],question=question),temp);temp.replace(path);engine.release_cache([path]);total+=1
                        del temporal,visual
                    del pixels,features;gc.collect();torch.cuda.empty_cache()
                del images
        save_json(OUT/'cache_result.json',dict(passed=True,manifest_sha256=signature,new_features=total,
            feature_files=len(list((STORAGE/'features').glob('*.pt'))),peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2))
        return
    from peft import PeftModel
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    token=model.img_context_token_id;language=model.language_model;model.language_model=None
    del model;gc.collect();torch.cuda.empty_cache()
    language.is_loaded_in_4bit=True
    language=PeftModel.from_pretrained(language,str(ADAPTER),local_files_only=True).eval();language.requires_grad_(False)
    language.config.use_cache=True;torch.cuda.reset_peak_memory_stats()
    eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0];menu=category_menu()
    allowed=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
    def generate(case,view,turn,variant,history=None):
        original_turn=2 if turn==-1 else turn
        path=feature_path(case['case_id'],view,original_turn);cached=torch.load(path,map_location='cpu')
        if (cached['manifest_sha256']!=signature or cached['source_sha256']!=case['source_sha256'] or cached['question']!=QUESTIONS[original_turn]):
            raise ValueError('Stale visual feature cache.')
        row=inference_row(case['case_id']);past=list(history or [])
        while True:
            item=build_item(metadata,tokenizer,row,turn,cached['visual'],menu,history_override=past)
            n=item['prefix_length']
            if n<=manifest['max_prefix_tokens']:break
            if not past:raise ValueError('Context exceeds memory-tested budget.')
            past=past[2:]
        ids=item['input_ids'][:n].unsqueeze(0).to('cuda');start=time.monotonic()
        context=language.disable_adapter() if variant=='base' else nullcontext()
        with context,torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            values=language.get_input_embeddings()(ids)
            values[ids==token]=cached['visual'].to(device='cuda',dtype=values.dtype)
            kwargs=dict(max_new_tokens=max(map(len,allowed))+2 if turn==-1 else manifest['max_new_tokens'],
                do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
            if turn==-1:kwargs['logits_processor']=[category_processor(allowed,tokenizer.bos_token_id,eos)]
            generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),**kwargs)
            answer=clean_prediction(tokenizer.decode(generated[0],skip_special_tokens=True).strip())
        if not answer:raise ValueError('Empty model generation.')
        result=dict(model_output=answer,input_tokens=n,history_messages_supplied=len(past),seconds=round(time.monotonic()-start,3),cached_response=False)
        del cached,item,ids,values,generated;engine.release_cache([path]);return result
    for number,case in enumerate(manifest['cases'],1):
        for variant in VARIANTS:
            path=OUT/f"{case['case_id']}.{variant}.json"
            saved=read(path) if path.exists() else dict(manifest_sha256=signature,case_id=case['case_id'],variant=variant,source_sha256=case['source_sha256'],views={})
            if (saved['manifest_sha256']!=signature or saved['case_id']!=case['case_id'] or saved['variant']!=variant
                    or saved['source_sha256']!=case['source_sha256']):raise ValueError('Stale model predictions.')
            for view in VIEWS:
                if view in saved['views']:continue
                engine.progress('Comparing frozen-model category views',video_index=number,videos=len(manifest['cases']),variant=variant,view=view)
                value=generate(case,view,-1,variant)
                if value['model_output'] not in {f'SDP-{i:02d}' for i in range(1,21)}:raise ValueError('Invalid constrained category.')
                saved['views'][view]=value;save_json(path,saved)
            selected=vote_windows({v:x['model_output'] for v,x in saved['views'].items()});saved['window_vote']=selected
            if case['qualitative']:
                for arm,view in [('whole','whole'),('windowed',selected['selected_view'])]:
                    if arm in saved.get('dialogues',{}):continue
                    history=[];turns=[]
                    for turn in [0,2]:
                        engine.progress('Checking genuine multi-turn window replies',video_index=number,videos=len(manifest['cases']),variant=variant,arm=arm,turn=turn)
                        reply=generate(case,view,turn,variant,history);reply.update(question=QUESTIONS[turn],view=view);turns.append(reply)
                        history.extend([dict(role='user',content=QUESTIONS[turn]),dict(role='assistant',content=reply['model_output'])])
                    saved.setdefault('dialogues',{})[arm]=turns;save_json(path,saved)
            save_json(path,saved)
    save_json(OUT/'generate_result.json',dict(passed=True,manifest_sha256=signature,peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,
        category_generations=manifest['expected_category_generations'],dialogue_replies=manifest['expected_dialogue_replies'],weights_updated=False))


def score():
    manifest=preflight();signature=digest(OUT/'manifest.json');references=read(OUT/'references.json');rows=[];dialogues=[]
    for case in manifest['cases']:
        ref=references[case['case_id']]
        for variant in VARIANTS:
            saved=read(OUT/f"{case['case_id']}.{variant}.json")
            if (saved['manifest_sha256']!=signature or set(saved['views'])!=set(VIEWS) or saved['case_id']!=case['case_id']
                    or saved['variant']!=variant or saved['source_sha256']!=case['source_sha256']):raise ValueError('Incomplete predictions.')
            vote=vote_windows({v:x['model_output'] for v,x in saved['views'].items()})
            rows.append(dict(case_id=case['case_id'],variant=variant,**ref,
                whole=saved['views']['whole']['model_output'],windowed=vote['category'],window_vote=vote,
                window_predictions={v:saved['views'][v]['model_output'] for v in VIEWS[1:]}))
            if case['qualitative']:dialogues.append(dict(variant=variant,**ref,dialogues=saved['dialogues']))
    metrics={}
    for variant in VARIANTS:
        selected=[r for r in rows if r['variant']==variant and r['scope']=='validation'];normal=[r for r in selected if not r['has_violation']];events=[r for r in selected if r['has_violation']]
        metrics[variant]={arm:dict(category_correct=sum(r[arm]==r['category'] for r in selected),videos=len(selected),
            normal_false_positives=sum(int(r[arm][-2:])<18 for r in normal),normal_videos=len(normal),
            event_detections=sum(int(r[arm][-2:])<18 for r in events),event_videos=len(events)) for arm in ('whole','windowed')}
    result=dict(technical_checks_passed=True,manifest_sha256=signature,metrics=metrics,predictions=rows,qualitative_dialogues=dialogues,
        fresh_category_generations=manifest['expected_category_generations'],fresh_dialogue_replies=manifest['expected_dialogue_replies'],
        training_performed=False,shaheen_changed=False,production_approved=False,manual_dialogue_factual_review_required=True,scope=manifest['scope'])
    save_json(OUT/'results.json',result)
    esc=lambda x:html.escape(str(x));body=['<h2>Category comparison</h2><pre>'+esc(json.dumps(metrics,indent=2))+'</pre>']
    body.append('<table><tr><th>Video</th><th>Scope</th><th>Model</th><th>Reference</th><th>Whole</th><th>Window vote</th><th>Three windows</th></tr>')
    for r in rows:body.append('<tr>'+''.join('<td>'+esc(r[k])+'</td>' for k in ['video_id','scope','variant','category','whole','windowed','window_predictions'])+'</tr>')
    body.append('</table><h2>Actual generated-history dialogues</h2>')
    for r in dialogues:
        body.append('<h3>'+esc(r['video_id']+' / '+r['variant'])+'</h3><table><tr><th>Question</th><th>Whole video</th><th>Selected window</th></tr>')
        for i in range(2):body.append('<tr><td>'+esc(r['dialogues']['whole'][i]['question'])+'</td>'+''.join('<td>'+esc(r['dialogues'][arm][i]['model_output'])+'</td>' for arm in ['whole','windowed'])+'</tr>')
        body.append('</table>')
    (OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>SAMA window comparison</title><style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:20px;line-height:1.5}td,th{border:1px solid #ccd;padding:10px;vertical-align:top}table{border-collapse:collapse;width:100%}aside{padding:15px;background:#fff2d2}</style><h1>Frozen SAMA-8B: full video versus windows</h1><aside>'+esc(manifest['scope'])+' No labels, reference answers or event timestamps were passed to generation. Window voting is a prespecified inference rule; valid category format does not guarantee accuracy. Qualitative hard cases are reported separately. Weights and SHAHEEN are unchanged.</aside>'+''.join(body))
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=['prepare','cache','generate','score']);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='score':score()
    else:gpu_stage(args.stage)
