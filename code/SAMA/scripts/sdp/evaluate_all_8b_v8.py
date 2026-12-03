#!/usr/bin/env python3
"""Frozen V6/V8 audit on every available annotated source; never train here."""
import argparse
from collections import Counter
import copy
import csv
import gc
import html
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import prepare_8b_v8 as data
import pilot_8b_v8 as pilot
import finetune_8b_v8 as training
from test_sama_videos import save_json

OUT = data.SDP / 'SDP-sama/all_examples_8b_v8'
STORAGE = pilot.STORAGE.parent / 'SAMA_8B_ALL_EXAMPLES_V8'
VARIANTS = ('v6', 'v8')
ARMS = ('category', 'direct', 'generic', 'scene', 'followup')
SCENE = 'What happens in this video?'
QUESTIONS = dict(category=data.QUESTIONS[2], direct=data.QUESTIONS[0],
                 generic=data.QUESTIONS[2], scene=SCENE, followup=data.QUESTIONS[1])
TASK = dict(category=-1, direct=0, generic=2, scene=0, followup=1)


def source_files():
    names = ['evaluate_all_8b_v8.py', 'prepare_8b_v8.py', 'pilot_8b_v8.py',
             'finetune_8b_v8.py', 'finetune_sama_8b.py', 'finetune_8b_v2_pilot.py',
             'finetune_8b_v3.py', 'run_sama.py', 'run_8b_finetuning.py',
             'resume_work.py', 'test_sama_videos.py']
    return [Path(__file__).parent / name for name in names]


def prepare():
    training.preflight()
    partitions = {s: data.rows(data.GROUND / (s + '.jsonl')) for s in data.SPLITS}
    data.validate_splits(partitions)
    ground = data.read(data.GROUND / 'data_summary.json')
    OUT.mkdir(exist_ok=True)
    (OUT / 'predictions').mkdir(exist_ok=True)
    (STORAGE / 'features').mkdir(parents=True, exist_ok=True)
    cases = []; references = {}
    for split, rows in partitions.items():
        for source in rows:
            if data.digest(source['video']) != source['source_video_sha256']:
                raise ValueError('Source bytes changed: ' + source['video_id'])
            row = data.make_row(source, split)
            features = {arm: str(pilot.feature_path(row, 2 if TASK[arm] == -1 else TASK[arm])) for arm in ARMS}
            features['scene'] = str(data.FEATURES / ("sama_" + row['video_id'].replace('.', '_') + '.turn0.pt'))
            for arm in ['direct', 'followup']:
                if split not in ['train', 'validation']:
                    features[arm] = str(STORAGE / 'features' / (row['id'] + '.' + arm + '.pt'))
            cases.append(dict(id=row['id'], source=row['video'], source_video_sha256=row['source_video_sha256'],
                              frame_count=row['frame_count'], split=split, features=features))
            references[row['id']] = dict(video_id=row['video_id'], split=split, category=row['class_id'],
                category_name=row['category_name'], has_violation=row['has_violation'],
                context_evidence_required=row['context_evidence_required'], visual_evidence_independently_confirmed=False)
    signature = data.digest(data.OUT / 'data_summary.json')
    release = data.read(data.RELEASE)
    adapters = dict(v6=release['adapter'], v8=str(pilot.STORAGE / 'adapter'))
    adapter_sha = {k: data.digest(Path(p) / 'adapter_model.safetensors') for k, p in adapters.items()}
    if adapter_sha['v6'] != release['adapter_sha256'] or adapter_sha['v8'] != data.read(data.OUT / 'quality_decision.json')['adapter_sha256']:
        raise ValueError('Frozen selected adapters changed.')
    inputs = {str(p): data.digest(p) for p in source_files()}
    for p in [data.GROUND / (s + '.jsonl') for s in data.SPLITS] + [data.GROUND / 'data_summary.json',
            data.OUT / 'data_summary.json', data.OUT / 'reference_v6.json', data.OUT / 'selected_evaluation.json',
            data.SDP / '.checkpoints/SAMA_8B/weights_manifest.json']:
        inputs[str(p)] = data.digest(p)
    inputs.update(ground['inputs_sha256'])
    data.save_once(OUT / 'references.json', data.encoded(references))
    inputs[str(OUT / 'references.json')] = data.digest(OUT / 'references.json')
    manifest = dict(schema='sama-frozen-all-examples-v6-v8-v1', cases=cases, adapters=adapters,
        adapter_sha256=adapter_sha, inputs_sha256=inputs, v8_dataset_sha256=signature,
        categories={r['class_id']:r['catalog']['name_en'].strip() for rs in partitions.values() for r in rs},
        split_counts={s: len(rs) for s,rs in partitions.items()}, missing_sources=ground['missing_sources'],
        max_prefix_tokens=1888, max_new_tokens=80, expected_replies=len(cases)*len(VARIANTS)*len(ARMS),
        expected_reused_replies=150, expected_new_features=68,
        user_instruction='Continue on all the examples', client_date='2026-12-02',
        protocol='User-authorized descriptive audit of all available examples using fixed V6 and selected step-122 V8. No training, checkpoint selection, or promotion.',
        heldout_disclosure='The 20 development sources were previously reserved from this language audit. This audit consumes that holdout; the 14 test sources were used in earlier research. Training results are resubstitution, not generalization.',
        inference='Whole video, original 32 sparse / 5 dense feature recipe; no supplied categories, reference answers or event timestamps in model input. The same global 20-category menu is used only for constrained IDs.',
        open_ended_scoring='Canonical-name/ID matching and heuristic violation claims, not semantic accuracy. Unmapped text is not a correct negative or a verified abstention.',
        training_performed=False, checkpoint_selection_performed=False, production_approved=False)
    data.save_once(OUT / 'references.json', data.encoded(references))
    data.save_once(OUT / 'manifest.json', data.encoded(manifest))
    reuse_validation(manifest)
    print(json.dumps(dict(prepared=True, videos=len(cases), split_counts=manifest['split_counts'],
        replies=manifest['expected_replies'], reused_replies=150, missing_sources=ground['missing_sources'])))


def preflight(root=OUT):
    manifest = data.read(root / 'manifest.json')
    for p, expected in manifest['inputs_sha256'].items():
        if data.digest(p) != expected: raise ValueError('Audit input changed: ' + p)
    for variant, folder in manifest['adapters'].items():
        if data.digest(Path(folder) / 'adapter_model.safetensors') != manifest['adapter_sha256'][variant]:
            raise ValueError('Audit adapter changed: ' + variant)
    ids = [c['id'] for c in manifest['cases']]
    if len(ids) != len(set(ids)) or Counter(c['split'] for c in manifest['cases']) != manifest['split_counts']:
        raise ValueError('Audit case identities or split membership changed.')
    return manifest


def prediction_path(case, variant): return OUT / 'predictions' / (case['id'] + '.' + variant + '.json')


def empty_prediction(case, variant, manifest):
    return dict(case_id=case['id'], variant=variant, source_sha256=case['source_video_sha256'],
                adapter_sha256=manifest['adapter_sha256'][variant], manifest_sha256=data.digest(OUT/'manifest.json'), replies={})


def validate_prediction(saved, case, variant, manifest):
    expected = empty_prediction(case, variant, manifest)
    if any(saved.get(k) != v for k,v in expected.items() if k != 'replies'):
        raise ValueError('Stale saved generation.')
    if set(saved['replies']) - set(ARMS): raise ValueError('Unknown saved generation arm.')
    for arm, reply in saved['replies'].items():
        if (not isinstance(reply.get('model_output'),str) or not reply['model_output'].strip()
                or reply.get('question') != QUESTIONS[arm] or reply.get('cached_response') is not False
                or reply.get('history_messages_supplied') != (2 if arm=='followup' else 0)):
            raise ValueError('Incomplete generation provenance.')
        if arm == 'category' and reply['model_output'] not in manifest['categories']:
            raise ValueError('Unknown constrained category.')
        if arm == 'followup':
            scene = saved['replies'].get('scene', {}).get('model_output')
            if reply.get('history') != [dict(role='user',content=SCENE),dict(role='assistant',content=scene)]:
                raise ValueError('Follow-up must use its actual model-generated scene.')
    return saved


def reuse_validation(manifest):
    """Reuse only matching fixed-protocol generations, recording their origin."""
    for variant, name in [('v6', 'reference_v6.json'), ('v8', 'selected_evaluation.json')]:
        source = data.OUT / name; value = data.read(source)
        if value['dataset_sha256'] != manifest['v8_dataset_sha256'] or value['reference_answers_supplied'] is not False:
            raise ValueError('Validation generation provenance differs.')
        by_sha = {p['source_sha256']: p for p in value['predictions']}
        for case in manifest['cases']:
            if case['split'] != 'validation': continue
            path = prediction_path(case,variant)
            if path.exists():
                validate_prediction(data.read(path),case,variant,manifest); continue
            old = by_sha[case['source_video_sha256']]; saved=empty_prediction(case,variant,manifest)
            for arm in ARMS:
                reply = (dict(model_output=old['category_prediction'], history_messages_supplied=0,
                              cached_response=False) if arm=='category' else copy.deepcopy(old[arm]))
                reply.update(question=QUESTIONS[arm], evaluation_reused_saved_generation=True,
                    original_result=str(source), original_result_sha256=data.digest(source))
                if arm=='followup': reply['history']=[dict(role='user',content=SCENE),dict(role='assistant',content=old['scene']['model_output'])]
                saved['replies'][arm]=reply
            save_json(path,validate_prediction(saved,case,variant,manifest))


def request_for(case, arm, history=None):
    request=data.inference_input(case,TASK[arm],history,history_source='model_generated' if history else None)
    if arm=='scene': request['row']['messages'][0]['content']=SCENE
    return request


def gpu_stage(stage):
    manifest=preflight();signature=data.digest(OUT/'manifest.json')
    from resume_work import GPU_UUID, gpu_readings
    from run_8b_finetuning import fans_ready
    if (os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid())
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or not fans_ready()):
        raise ValueError('Use guarded --v8-all with GPU 1 and full fan targets.')
    gpu_readings(200)
    import torch
    import finetune_sama_8b as engine
    from run_sama import load_runtime,parse_args,read_frames,clean_prediction
    from finetune_8b_v2_pilot import build_item,category_menu
    from finetune_8b_v3 import category_processor
    if torch.cuda.device_count()!=1: raise ValueError('Only physical GPU 1 may be visible.')
    torch.set_num_threads(2);torch.manual_seed(20261202);engine.ROOT=OUT
    engine.progress('Loading fixed SAMA-8B for all-example '+stage)
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','80']))
    def visual_for(case,arm):
        path=Path(case['features'][arm]);cached=torch.load(path,map_location='cpu')
        question=QUESTIONS[arm]
        if (cached.get('source_sha256')!=case['source_video_sha256'] or cached.get('question')!=question
                or cached.get('recipe')!=pilot.RECIPE): raise ValueError('Visual source/question/recipe mismatch.')
        if arm in ['direct','followup'] and cached.get('v8_dataset_sha256')!=manifest['v8_dataset_sha256']:
            raise ValueError('Different question-feature dataset.')
        if case['split'] in ['test','development'] and arm in ['direct','followup'] and cached.get('all_examples_manifest_sha256')!=signature:
            raise ValueError('Different all-example feature manifest.')
        visual=cached['visual'];n=len(set(round(i*(case['frame_count']-1)/31) for i in range(32)))
        if visual.dtype!=torch.float16 or tuple(visual.shape)!=(1280+n,4096) or not bool(torch.isfinite(visual).all()):
            raise ValueError('Invalid visual tensor.')
        sha=data.digest(path);engine.release_cache([path]);return visual,sha
    if stage=='cache':
        created=0;checked=0
        with torch.no_grad():
            for index,case in enumerate(manifest['cases'],1):
                pending=[]
                for arm in ['direct','followup']:
                    if Path(case['features'][arm]).exists():
                        visual_for(case,arm);checked+=1
                    else: pending.append(arm)
                if not pending: continue
                if data.digest(case['source'])!=case['source_video_sha256']:raise ValueError('Source video changed.')
                engine.progress('Caching remaining all-example question features',video_index=index,videos=len(manifest['cases']),new_features=created)
                indices=sorted(set(round(i*(case['frame_count']-1)/31) for i in range(32)))
                images=read_frames(case['source'],indices)
                pixels=torch.stack([model.transformer(image) for image in images]).to('cuda',dtype=torch.float16)
                features=torch.cat([model.extract_feature(b) for b in pixels.split(2)],dim=0)
                dense=[round(i*(len(indices)-1)/4) for i in range(5)]
                for arm in pending:
                    temporal=model.spatial_temporal_token_generation(features,[[QUESTIONS[arm]]],[len(indices)],None,None,None,None,None)
                    visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
                    path=Path(case['features'][arm]);temporary=path.with_suffix('.partial')
                    torch.save(dict(visual=visual.cpu().half(),recipe=pilot.RECIPE,source_sha256=case['source_video_sha256'],
                        question=QUESTIONS[arm],v8_dataset_sha256=manifest['v8_dataset_sha256'],all_examples_manifest_sha256=signature),temporary)
                    temporary.replace(path);engine.release_cache([path]);created+=1;del temporal,visual
                del images,pixels,features;gc.collect();torch.cuda.empty_cache()
        save_json(OUT/'cache_result.json',dict(passed=True,manifest_sha256=signature,new_features_created=created,existing_features_checked=checked,
            peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2)))
        return
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    context_token=model.img_context_token_id
    # Preserve the exact non-quantized FP32/FP16 preparation used for the V6/V8 reference results.
    language=engine.language_only(model,target_modules=pilot.LORA_TARGETS)
    del model;gc.collect();torch.cuda.empty_cache()
    language.eval();language.requires_grad_(False)
    eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    allowed=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)];menu=category_menu()
    generated_count=0;started=time.monotonic()
    for variant in VARIANTS:
        state=set_peft_model_state_dict(language,load_file(str(Path(manifest['adapters'][variant])/'adapter_model.safetensors')))
        if state.unexpected_keys or any('lora_' in k for k in state.missing_keys):raise ValueError('Incomplete frozen adapter load.')
        for index,case in enumerate(manifest['cases'],1):
            path=prediction_path(case,variant)
            saved=validate_prediction(data.read(path),case,variant,manifest) if path.exists() else empty_prediction(case,variant,manifest)
            for arm in ARMS:
                if arm in saved['replies']: continue
                past=([dict(role='user',content=SCENE),dict(role='assistant',content=saved['replies']['scene']['model_output'])] if arm=='followup' else [])
                request=request_for(case,arm,past)
                visual,feature_sha=visual_for(case,arm)
                item=build_item(metadata,tokenizer,request['row'],TASK[arm],visual,menu,history_override=request['history'])
                n=item['prefix_length']
                if n>manifest['max_prefix_tokens']:raise ValueError('Context exceeds tested memory budget.')
                ids=item['input_ids'][:n].unsqueeze(0).to('cuda');tick=time.monotonic()
                engine.progress('Auditing all examples with frozen adapters',variant=variant,video_index=index,videos=len(manifest['cases']),
                    split=case['split'],arm=arm,new_replies=generated_count,elapsed_seconds=round(time.monotonic()-started))
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                    values=language.get_input_embeddings()(ids);values[ids==context_token]=visual.to(device='cuda',dtype=values.dtype)
                    kwargs=dict(max_new_tokens=max(map(len,allowed))+2 if arm=='category' else manifest['max_new_tokens'],
                        do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
                    if arm=='category':kwargs['logits_processor']=[category_processor(allowed,tokenizer.bos_token_id,eos)]
                    result=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),**kwargs)
                    text=clean_prediction(tokenizer.decode(result[0],skip_special_tokens=True).strip())
                saved['replies'][arm]=dict(model_output=text,question=QUESTIONS[arm],history_messages_supplied=len(past),history=past,
                    input_tokens=n,cached_response=False,evaluation_reused_saved_generation=False,feature_sha256=feature_sha,
                    generation_seconds=round(time.monotonic()-tick,3))
                validate_prediction(saved,case,variant,manifest);save_json(path,saved);generated_count+=1
                del ids,values,result,visual,item
    save_json(OUT/'generate_result.json',dict(passed=True,manifest_sha256=signature,new_replies_this_invocation=generated_count,
        peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2),elapsed_seconds=round(time.monotonic()-started),weights_updated=False))


def scored_prediction(case,variant,manifest,reference):
    saved=validate_prediction(data.read(prediction_path(case,variant)),case,variant,manifest)
    if set(saved['replies'])!=set(ARMS):raise ValueError('Audit generation incomplete.')
    replies=saved['replies'];arms={}
    for arm in ['direct','generic','followup']:
        category=training.parsed_category(replies[arm]['model_output'],manifest['categories'])
        arms[arm]=dict(replies[arm],category=category,violation_claim=training.violation_claim(replies[arm]['model_output'],category))
    return dict(variant=variant,case_id=case['id'],source_sha256=case['source_video_sha256'],**reference,
        reference_category=reference['category'],category_prediction=replies['category']['model_output'],scene=replies['scene'],**arms)


def wilson(correct,total):
    if not total:return None
    z=1.95996398454;p=correct/total;d=1+z*z/total
    center=(p+z*z/(2*total))/d;half=z*((p*(1-p)/total+z*z/(4*total*total))**.5)/d
    return [round(center-half,4),round(center+half,4)]


def score():
    manifest=preflight();references=data.read(OUT/'references.json');predictions=[]
    for case in manifest['cases']:
        for variant in VARIANTS:predictions.append(scored_prediction(case,variant,manifest,references[case['id']]))
    metrics={};per_class={}
    for split in (*data.SPLITS,'all_pooled'):
        metrics[split]={};per_class[split]={}
        for variant in VARIANTS:
            rows=[p for p in predictions if p['variant']==variant and (split=='all_pooled' or p['split']==split)]
            value=training.metrics(rows);value.pop('score');value.pop('non_regression_passed')
            value['category_accuracy']=value['category_correct']/len(rows)
            value['category_accuracy_wilson95']=wilson(value['category_correct'],len(rows))
            classes=[]
            for category in sorted(manifest['categories']):
                selected=[p for p in rows if p['reference_category']==category]
                predicted=[p for p in rows if p['category_prediction']==category]
                correct=sum(p['category_prediction']==category for p in selected)
                classes.append(dict(category=category,category_name=manifest['categories'][category],videos=len(selected),
                    correct=correct,predicted=len(predicted),recall=correct/len(selected) if selected else None))
            value['category_macro_recall_present_classes']=sum(c['recall'] for c in classes if c['videos'])/sum(bool(c['videos']) for c in classes)
            value['present_classes']=sum(bool(c['videos']) for c in classes)
            value['constrained_followup_same_mapped_category']=sum(p['category_prediction']==p['followup']['category'] for p in rows)
            value['direct_followup_same_mapped_category']=sum(p['direct']['category'] is not None and p['direct']['category']==p['followup']['category'] for p in rows)
            metrics[split][variant]=value;per_class[split][variant]=classes
    reused=0;fresh=0
    for case in manifest['cases']:
        for variant in VARIANTS:
            for reply in data.read(prediction_path(case,variant))['replies'].values():
                if reply['evaluation_reused_saved_generation']:reused+=1
                else:fresh+=1
    if reused!=manifest['expected_reused_replies'] or fresh+reused!=manifest['expected_replies']:
        raise ValueError('Generation counts do not match the pinned protocol.')
    result=dict(technical_checks_passed=True,manifest_sha256=data.digest(OUT/'manifest.json'),metrics=metrics,per_class=per_class,
        predictions=predictions,fresh_model_replies=fresh,reused_model_replies=reused,missing_sources=manifest['missing_sources'],
        manual_normal_claim_review_required=True,open_ended_scoring=manifest['open_ended_scoring'],
        heldout_disclosure=manifest['heldout_disclosure'],training_performed=False,checkpoint_selection_performed=False,
        shaheen_model_changed=False,production_approved=False)
    save_json(OUT/'results.json',result)
    fields=['video_id','split','variant','reference_category','category_prediction','context_evidence_required']
    fields += [arm+'_'+kind for arm in ['direct','generic','followup'] for kind in ['category','model_output']]
    text=io.StringIO();writer=csv.DictWriter(text,fieldnames=fields);writer.writeheader()
    for p in predictions:
        row={k:p[k] for k in fields if k in p}
        for arm in ['direct','generic','followup']:
            row.update({arm+'_'+kind:p[arm][kind] for kind in ['category','model_output']})
        writer.writerow(row)
    (OUT/'predictions.csv').write_text(text.getvalue())
    normals=[dict(video_id=p['video_id'],split=p['split'],variant=p['variant'],reference_category=p['reference_category'],
        **{a:p[a] for a in ['direct','generic','followup']}) for p in predictions if not p['has_violation']]
    save_json(OUT/'normal_answers_for_review.json',normals)
    render(manifest,result)
    print(json.dumps(dict(metrics=metrics,fresh_replies=fresh,reused_replies=reused)))


def render(manifest,result):
    esc=lambda s:html.escape(str(s));body=['<h1>All-example SAMA-8B comparison</h1>',
        '<p>'+esc(manifest['protocol'])+'</p><p>'+esc(manifest['heldout_disclosure'])+'</p>',
        '<p>171 sources; missing 5.14 and 14.11. Training and pooled results do not measure generalization. Each follow-up uses the actual generated scene. No reference answers or timestamps enter generation.</p>',
        '<p>'+esc(manifest['open_ended_scoring'])+'</p>',
        '<table><tr><th>Split</th><th>Model</th><th>Category ID</th><th>Normal false positives</th><th>Event detections</th><th>Direct / generic / follow-up canonical matches</th></tr>']
    for split,values in result['metrics'].items():
        for variant,m in values.items():
            cells=[split,variant,f"{m['category_correct']}/{m['videos']}",f"{m['normal_category_false_positives']}/{m['normal_videos']}",
                f"{m['event_detections']}/{m['event_videos']}", ' / '.join(str(m[a+'_exact_category_matches']) for a in ['direct','generic','followup'])]
            body.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
    body.append('</table><h2>Actual model answers</h2><input id="search" placeholder="Filter by video, split, model, or text" style="width:100%;padding:12px">')
    for p in result['predictions']:
        header=p['video_id']+' · '+p['split']+' · '+p['variant']+' · reference '+p['reference_category']+' '+p['category_name']
        body.append('<details><summary>'+esc(header)+'</summary><p>Constrained ID: '+esc(p['category_prediction'])+'</p>')
        for arm in ['direct','generic','scene','followup']:
            reply=p[arm];provenance='previous validation generation' if reply['evaluation_reused_saved_generation'] else 'fresh model generation'
            body.append('<p><b>'+esc(arm+': '+QUESTIONS[arm])+'</b><br>'+esc(reply['model_output'])+'<br><small>'+esc(provenance)+'</small></p>')
        body.append('</details>')
    body.append('<script>document.querySelector("#search").addEventListener("input",e=>{const q=e.target.value.toLowerCase();document.querySelectorAll("details").forEach(d=>d.hidden=!d.textContent.toLowerCase().includes(q))})</script>')
    (OUT/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>SAMA all-example audit</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto;padding:15px;line-height:1.5}table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #ccd;text-align:left}details{border:1px solid #ccd;padding:12px;margin:10px 0}summary{cursor:pointer}small{color:#555}</style>'+''.join(body)+'</html>')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['prepare','cache','generate','score']);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='score':score()
    else:gpu_stage(args.stage)
