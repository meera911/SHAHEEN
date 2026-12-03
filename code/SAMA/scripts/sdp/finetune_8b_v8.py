#!/usr/bin/env python3
"""Complete V8 question caches, train covered natural-category QA, and compare."""
import argparse
import copy
import gc
import html
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unicodedata

import prepare_8b_v8 as data
import pilot_8b_v8 as pilot
from test_sama_videos import save_json

OUT=data.OUT
STORAGE=pilot.STORAGE


def normalized(text):return re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',text).casefold()).strip()


def parsed_category(text,categories):
    names={key for key,name in categories.items() if re.search(r'(?<!\w)'+re.escape(normalized(name))+r'(?!\w)',normalized(text))}
    ids=set(re.findall(r'\bSDP-(?:0[1-9]|1[0-9]|20)\b',text,re.I));ids={s.upper() for s in ids}
    matches=names|ids
    return next(iter(matches)) if len(matches)==1 else None


def violation_claim(text,category):
    if category:return int(category[-2:])<18
    lower=normalized(text)
    if re.search(r'\bno (?:traffic )?violation\b|\bno (?:clear|apparent|visible) (?:traffic )?violation\b|\bnormal driving\b',lower):return False
    if re.search(r'uncertain|insufficient|cannot determine|not enough|unclear',lower):return None
    if re.search(r'violation|speeding|tailgating|red light|without signal|wrong side|wrong direction|u turn|distract|unsafe tire',lower):return True
    return None


def metrics(predictions,reference=None):
    events=[p for p in predictions if p['has_violation']];normal=[p for p in predictions if not p['has_violation']];n=len(predictions)
    result=dict(videos=n,event_videos=len(events),normal_videos=len(normal),
        category_correct=sum(p['category_prediction']==p['reference_category'] for p in predictions),
        event_detections=sum(int(p['category_prediction'][-2:])<18 for p in events),
        normal_category_false_positives=sum(int(p['category_prediction'][-2:])<18 for p in normal))
    for arm in ['direct','generic','followup']:
        result[arm+'_exact_category_matches']=sum(p[arm]['category']==p['reference_category'] for p in predictions)
        result[arm+'_normal_false_claims']=sum(p[arm]['violation_claim'] is True for p in normal)
        result[arm+'_normal_abstentions']=sum(p[arm]['violation_claim'] is None for p in normal)
        result[arm+'_unmapped_answers']=sum(p[arm]['category'] is None for p in predictions)
    if reference:
        result['non_regression_passed']=(result['category_correct']>=reference['category_correct']
            and result['event_detections']>=reference['event_detections']
            and result['normal_category_false_positives']<=reference['normal_category_false_positives']
            and all(result[a+'_normal_false_claims']<=reference[a+'_normal_false_claims'] for a in ['direct','generic','followup']))
    else:result['non_regression_passed']=True
    accuracy=(result['category_correct']+sum(result[a+'_exact_category_matches'] for a in ['direct','generic','followup']))/(4*max(1,n))
    false_claims=sum(result[a+'_normal_false_claims'] for a in ['direct','generic','followup'])/(3*max(1,len(normal)))
    event_miss=1-result['event_detections']/max(1,len(events))
    result['score']=accuracy-.5*false_claims-.25*event_miss-(10 if not result['non_regression_passed'] else 0)
    return result


def design():
    summary,records,_=pilot.preflight()
    if not data.read(OUT/'pilot_result.json').get('passed'):raise ValueError('Pass the V8 memory pilot first.')
    value=dict(schema='sama-8b-v8-covered-natural-category-training',dataset_sha256=data.digest(OUT/'data_summary.json'),
        worker_sha256=data.digest(Path(__file__)),model_manifest_sha256=data.digest(data.SDP/'.checkpoints/SAMA_8B/weights_manifest.json'),
        v6_adapter_sha256=data.read(data.RELEASE)['adapter_sha256'],initialization='Original base SAMA-8B with fresh attention/MLP LoRA; pilot weights are not reused.',
        learning_rate=2e-5,optimizer_steps=summary['planned_max_optimizer_steps'],first_evaluation_step=summary['first_selection_step'],
        evaluation_interval=summary['first_selection_step'],checkpoint_interval=16,early_stopping_patience=1,
        lora_targets=pilot.LORA_TARGETS,max_prefix_tokens=1888,max_new_tokens=80,
        selection='Combined constrained category and three genuine natural-category tasks, penalized for normal false claims and event misses; V6 non-regression gate.',
        reference_answers_in_generation=False,test_used=False,development_used=False,production_approved=False)
    data.save_once(OUT/'training_design.json',data.encoded(value));print(json.dumps(dict(ready=True,steps=value['optimizer_steps'],first_evaluation=value['first_evaluation_step'])))


def preflight(root=OUT):
    summary,records,_=pilot.preflight(root)
    plan=data.rows(root/'schedule.jsonl')
    value=data.read(root/'training_design.json')
    if (value['dataset_sha256']!=data.digest(root/'data_summary.json') or value['worker_sha256']!=data.digest(Path(__file__))
            or value['model_manifest_sha256']!=data.digest(data.SDP/'.checkpoints/SAMA_8B/weights_manifest.json')
            or value['v6_adapter_sha256']!=data.read(data.RELEASE)['adapter_sha256']):raise ValueError('V8 training design changed.')
    training_pairs(records['train'],plan)
    return summary,records,plan,value


def training_pairs(records,plan):
    if not isinstance(plan,list):raise ValueError('V8 training needs the source/task schedule, not the pilot design.')
    by_id={r['id']:r for r in records};result=[]
    for entry in plan:
        if not isinstance(entry,dict) or entry.get('source_id') not in by_id or entry.get('task') not in data.TASKS:
            raise ValueError('Unknown V8 training source/task entry.')
        result.append((by_id[entry['source_id']],entry['task']))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=['prepare','cache','train','evaluate']);args=parser.parse_args()
    if args.stage=='prepare':design();return
    summary,records,planned,config=preflight();signature=config['dataset_sha256']
    from resume_work import GPU_UUID,gpu_readings
    from run_8b_finetuning import fans_ready
    if (os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()) or
            os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or not fans_ready()):raise ValueError('Use guarded --v8 with GPU 1 and full fan targets.')
    gpu_readings(200)
    import torch
    import finetune_sama_8b as engine
    from run_sama import load_runtime,parse_args,read_frames,clean_prediction
    from finetune_8b_v2_pilot import build_item,category_menu
    from finetune_8b_v3 import category_processor
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    if torch.cuda.device_count()!=1:raise ValueError('Physical GPU 1 only.')
    torch.set_num_threads(2);engine.ROOT=OUT;engine.STORAGE=STORAGE
    paths=list((STORAGE/'features').glob('*.pt'));engine.release_cache(paths)
    engine.progress('Loading original SAMA-8B for V8 '+args.stage)
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','80']))
    if args.stage=='cache':
        torch.cuda.reset_peak_memory_stats();created=0
        with torch.no_grad():
            for index,row in enumerate(records['train']+records['validation'],1):
                pending=[]
                for turn in [0,1]:
                    path=pilot.feature_path(row,turn)
                    if path.exists():
                        cached=torch.load(path,map_location='cpu');pilot.visual_only(cached,row,turn,signature);del cached;engine.release_cache([path])
                    else:pending.append(turn)
                if not pending:continue
                if data.digest(row['video'])!=row['source_video_sha256']:raise ValueError('V8 video changed.')
                engine.progress('Caching V8 natural question features',video_index=index,videos=137,video=row['video_id'])
                indices=sorted(set(round(i*(row['frame_count']-1)/31) for i in range(32)))
                images=read_frames(row['video'],indices)
                pixels=torch.stack([model.transformer(image) for image in images]).to('cuda',dtype=torch.float16)
                features=torch.cat([model.extract_feature(b) for b in pixels.split(2)],dim=0);dense=[round(i*(len(indices)-1)/4) for i in range(5)]
                for turn in pending:
                    question=data.QUESTIONS[turn]
                    temporal=model.spatial_temporal_token_generation(features,[[question]],[len(indices)],None,None,None,None,None)
                    visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
                    path=pilot.feature_path(row,turn);temp=path.with_suffix('.partial')
                    torch.save(dict(visual=visual.cpu().half(),recipe=pilot.RECIPE,source_sha256=row['source_video_sha256'],
                        question=question,v8_dataset_sha256=signature),temp);temp.replace(path);engine.release_cache([path]);created+=1;del temporal,visual
                del images,pixels,features;gc.collect();torch.cuda.empty_cache()
        save_json(OUT/'cache_result.json',dict(passed=True,dataset_sha256=signature,new_features_created=created,
            total_new_feature_files=len(list((STORAGE/'features').glob('*.pt'))),reused_native_features=137,
            peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2)))
        return
    if not data.read(OUT/'cache_result.json').get('passed'):raise ValueError('Complete the V8 question cache first.')
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    token=model.img_context_token_id;menu=category_menu();categories={r['class_id']:r['category_name'] for r in records['train']}
    eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    allowed=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
    def item_for(row,task,generation=False,history=None,scene=False):
        turn=2 if task==-1 else task
        path=(data.FEATURES/f"sama_{row['video_id'].replace('.','_')}.turn0.pt") if scene else pilot.feature_path(row,turn)
        cached=torch.load(path,map_location='cpu')
        if scene:
            if cached['recipe']!=pilot.RECIPE or cached['source_sha256']!=row['source_video_sha256'] or cached['question']!='What happens in this video?':raise ValueError('Scene feature mismatch.')
            visual=cached['visual']
        else:visual=pilot.visual_only(cached,row,turn,signature if turn!=2 else None)
        if generation:
            request=data.inference_input(row,task,history,history_source='model_generated' if history else None)
            source=request['row'];past=request['history']
            if scene:source['messages'][0]['content']='What happens in this video?'
        else:
            source=row;past=copy.deepcopy(row['training_history']['messages']) if task==1 and row.get('training_history') else []
        while True:
            item=build_item(metadata,tokenizer,source,task,visual,menu,history_override=past);n=item['prefix_length']
            if n<=config['max_prefix_tokens']:break
            if not past:raise ValueError('V8 context exceeds memory-tested limit.')
            past=past[2:]
        engine.release_cache([path]);return item,len(past)
    def generate(language,row,task,history=None,scene=False):
        item,used=item_for(row,task,True,history,scene);n=item['prefix_length']
        ids=item['input_ids'][:n].unsqueeze(0).to('cuda')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            values=language.get_input_embeddings()(ids);values[ids==token]=item['visual'].to(device='cuda',dtype=values.dtype)
            kwargs=dict(max_new_tokens=max(map(len,allowed))+2 if task==-1 else config['max_new_tokens'],do_sample=False,use_cache=True,
                bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
            if task==-1:kwargs['logits_processor']=[category_processor(allowed,tokenizer.bos_token_id,eos)]
            generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),**kwargs)
            text=clean_prediction(tokenizer.decode(generated[0],skip_special_tokens=True).strip())
        if not text:raise ValueError('Empty V8 model generation.')
        return dict(model_output=text,history_messages_supplied=used,input_tokens=n,cached_response=False)
    def quality(language,examples,context_token,step,save_name=None,reference=None):
        language.eval();predictions=[]
        for index,row in enumerate(records['validation'],1):
            engine.progress('Evaluating V8 natural category answers',checkpoint=step,video_index=index,videos=15)
            constrained=generate(language,row,-1)['model_output']
            if constrained not in categories:raise ValueError('Invalid constrained category.')
            direct=generate(language,row,0);generic=generate(language,row,2);scene=generate(language,row,0,scene=True)
            past=[dict(role='user',content='What happens in this video?'),dict(role='assistant',content=scene['model_output'])]
            follow=generate(language,row,1,past)
            values={}
            for arm,reply in [('direct',direct),('generic',generic),('followup',follow)]:
                category=parsed_category(reply['model_output'],categories);values[arm]=dict(reply,category=category,
                    violation_claim=violation_claim(reply['model_output'],category))
            predictions.append(dict(video_id=row['video_id'],source_sha256=row['source_video_sha256'],reference_category=row['class_id'],
                has_violation=row['has_violation'],category_prediction=constrained,scene=scene,**values))
        if reference is None and (OUT/'reference_v6.json').exists():reference=data.read(OUT/'reference_v6.json')
        result=dict(**metrics(predictions,reference),predictions=predictions,dataset_sha256=signature,
            exact_name_matching=True,normal_claim_detection='Automatic heuristic; raw normal answers require manual review.',
            reference_answers_supplied=False,scope='15 reused development-validation videos; not independent deployment accuracy.',production_approved=False)
        name=save_name or ('validation_step_'+str(step).zfill(4)+'.json');save_json(OUT/name,result);language.train();return result
    original=engine.language_only
    def language_only_with_reference(m):
        language=original(m,target_modules=pilot.LORA_TARGETS)
        if not (OUT/'reference_v6.json').exists():
            fresh={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(language).items()}
            release=data.read(data.RELEASE);path=Path(release['adapter'])/'adapter_model.safetensors'
            if data.digest(path)!=config['v6_adapter_sha256']:raise ValueError('V6 reference adapter changed.')
            state=set_peft_model_state_dict(language,load_file(str(path)))
            if state.unexpected_keys or any('lora_' in s for s in state.missing_keys):raise ValueError('Incomplete V6 state.')
            quality(language,[],token,'reference_v6','reference_v6.json',reference={})
            state=set_peft_model_state_dict(language,fresh)
            if state.unexpected_keys or any('lora_' in s for s in state.missing_keys):raise ValueError('Incomplete fresh adapter restore.')
            del fresh;gc.collect();torch.cuda.empty_cache()
        return language
    engine.language_only=language_only_with_reference
    engine.load_example=lambda row,task:item_for(row,task)[0]
    engine.training_examples=lambda _:training_pairs(records['train'],planned)
    engine.validation_examples=lambda rs:[(r,t) for r in rs for t in (-1,2)]
    engine.quality_hook=quality
    if args.stage=='train':
        engine.train(SimpleNamespace(stage='train',max_steps=config['optimizer_steps'],accumulation=4,learning_rate=config['learning_rate'],
            shuffle_examples=False,eval_every=config['evaluation_interval'],checkpoint_every=config['checkpoint_interval'],
            early_stopping_patience=config['early_stopping_patience']),model,tokenizer,records['train'],records['validation'])
        result=data.read(OUT/'train_result.json');result.update(dataset_sha256=signature,production_approved=False,
            selected_optimizer_step=data.read(STORAGE/'adapter/training_metadata.json')['optimizer_step'],
            first_selection_source_task_coverage=summary['first_selection_coverage'])
        save_json(OUT/'train_result.json',result);return
    if not data.read(OUT/'train_result.json').get('passed'):raise ValueError('V8 training has not completed.')
    language=engine.language_only(model);del model;gc.collect();torch.cuda.empty_cache()
    weights=STORAGE/'adapter/adapter_model.safetensors';state=set_peft_model_state_dict(language,load_file(str(weights)))
    if state.unexpected_keys or any('lora_' in s for s in state.missing_keys):raise ValueError('Incomplete V8 candidate adapter.')
    candidate=quality(language,[],token,'selected','selected_evaluation.json')
    reference=data.read(OUT/'reference_v6.json');base=data.read(OUT/'validation_step_0000.json')
    promoted=(candidate['non_regression_passed'] and candidate['score']>reference['score'])
    evaluation=dict(technical_checks_passed=True,dataset_sha256=signature,adapter_sha256=data.digest(weights),
        reference_v6=reference,base=base,candidate=candidate,development_gate_passed=promoted,
        training_performed=True,production_approved=False,review_required=True,test_used=False,development_used=False,
        scope=candidate['scope'],next_step='Inspect actual dialogue and native-mask runtime before any research exposure; independent evaluation is still required.')
    save_json(OUT/'evaluation.json',evaluation)
    fields=['category_correct','direct_exact_category_matches','generic_exact_category_matches','followup_exact_category_matches',
        'event_detections','normal_category_false_positives','direct_normal_false_claims','generic_normal_false_claims','followup_normal_false_claims']
    body=['<table><tr><th>Metric</th><th>Base</th><th>V6</th><th>V8</th></tr>']
    for field in fields:body.append('<tr><td>'+html.escape(field)+'</td>'+''.join('<td>'+str(v[field])+'</td>' for v in [base,reference,candidate])+'</tr>')
    body.append('</table>')
    for prediction in candidate['predictions']:
        body.append('<h2>'+html.escape(prediction['video_id']+' | '+prediction['reference_category'])+'</h2>')
        for arm in ['scene','direct','generic','followup']:body.append('<h3>'+arm+'</h3><p>'+html.escape(prediction[arm]['model_output'])+'</p>')
    (OUT/'evaluation.html').write_text('<!doctype html><meta charset="utf-8"><title>V8 SAMA comparison</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px;line-height:1.6}td,th{border:1px solid #ccd;padding:12px}table{border-collapse:collapse}aside{background:#fff2cc;padding:20px}</style><h1>Actual SAMA-8B V8 comparison</h1><aside>Reused development validation only. Genuine model generations with their own history; no reference answers supplied. Natural scores count exact supplied category names. Manual dialogue review is required. No production approval.</aside>'+''.join(body))
    print(json.dumps({k:candidate[k] for k in fields},indent=2))


if __name__=='__main__':main()
