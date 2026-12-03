#!/usr/bin/env python3
"""Matched V6 dialogue experiment using model-only event-presence estimates."""
import argparse
import copy
import gc
import html
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

import prepare_8b_v6 as v6
from prepare_8b_v6 import digest,read,OLD_FEATURES
from resume_work import SDP,GPU_UUID
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/detector_guided_dialogue_v1'
HEAD=SDP/'SDP-sama/event_head_cpu_v1'
CLASSIFIER=SDP/'SDP-sama/multiturn_8b_v7/validation_step_0000.json'
QUESTIONS=('What happens in this video?',
           'Which vehicle or road user is involved in that behavior?',
           'Which traffic violation, if any, occurs?')
CONTROLS=('2.9','3.5')
ARMS=('original_v6','detector_context_v6')


def hint_from_predictions(category_prediction,head_prediction):
    """Allowlist predictions: never serialize source/reference dictionaries."""
    category=category_prediction.get('predicted_category')
    if category is not None and not re.fullmatch(r'SDP-(?:0[1-9]|1[0-9]|20)',category):
        raise ValueError('Invalid classifier prediction.')
    present=head_prediction.get('predicted_event')
    if type(present) is not bool:raise ValueError('A real binary model prediction is required.')
    classifier=None if category is None else int(category[-2:])<18
    return dict(category_classifier_event=classifier,auxiliary_head_event=present,
        models_disagree=classifier is not None and classifier!=present)


def model_context(predictions):
    values={k:predictions[k] for k in ('category_classifier_event','auxiliary_head_event','models_disagree')}
    return ('\nAdditional estimates from two learned visual models for this clip: '+json.dumps(values,separators=(',',':'))+
        '\nThese are model predictions, not ground truth. They do not identify a violation type. '
        'Recheck the visible footage and correct earlier unsupported replies. '
        'Do not infer an infraction solely from an earlier reply or from either estimate. '
        'Do not invent plate numbers, unseen vehicle attributes, or causes. '
        'If no violation is visible, say so. If the evidence is insufficient, say that it is uncertain. '
        'Answer the question above directly using the visible video.')


def inference_row(row,turn,hint=None):
    # Deliberately exclude class_id, timestamps, reference answers and filenames.
    messages=[]
    for i,question in enumerate(QUESTIONS):
        messages.extend([dict(role='user',content=question+(model_context(hint) if hint is not None and i==turn else '')),
                         dict(role='assistant',content='')])
    return dict(id=row['id'],messages=messages)


def selected_ids(hints):
    disagreements=sorted(key for key,value in hints.items() if value['models_disagree'])
    return disagreements+[key for key in CONTROLS if key not in disagreements]


def inputs():
    _,data,_,_=v6.preflight()
    categories={p['video_id']:p for p in read(CLASSIFIER)['predictions']}
    presence={p['video_id']:p for p in read(HEAD/'results.json')['predictions']}
    available={r['video_id']:r for r in data['validation']}
    if set(categories)!=set(presence) or set(presence)!=set(available):raise ValueError('Detector sources do not match validation.')
    hints={key:hint_from_predictions(categories[key],presence[key]) for key in available}
    chosen=selected_ids(hints)
    for key in chosen:
        if [available[key]['messages'][2*i]['content'].replace('<video>\n','') for i in range(3)]!=list(QUESTIONS):
            raise ValueError('Only identical generic questions may enter the comparison.')
    return available,hints,chosen


def prepare():
    available,hints,chosen=inputs()
    paths=[v6.OUT/'data_summary.json',v6.OUT/'validation.jsonl',v6.OUT/'pilot_design.json',
        v6.STORAGE/'adapter/adapter_config.json',v6.STORAGE/'adapter/adapter_model.safetensors',
        CLASSIFIER,HEAD/'design.json',HEAD/'results.json',HEAD/'feature_manifest.json']
    head=read(HEAD/'results.json');paths.append(Path(head['checkpoint']))
    if digest(paths[-1])!=head['checkpoint_sha256']:raise ValueError('Event-head weights changed.')
    design=dict(schema='sama-detector-guided-dialogue-v1',input_sha256={str(p):digest(p) for p in paths},
        source_video_sha256={key:available[key]['source_video_sha256'] for key in chosen},video_ids=chosen,
        generic_questions=list(QUESTIONS),arms=list(ARMS),predicted_hints={key:hints[key] for key in chosen},
        prompt_context={key:model_context(hints[key]) for key in chosen},
        selection='All five detector disagreements and two prespecified agreement-event controls.',
        max_new_tokens=96,max_prefix_tokens=1888,reference_answers_in_generation=False,
        groundtruth_categories_in_hints=False,groundtruth_timestamps_in_hints=False,
        fresh_language_outputs=True,hint_predictions_reused=True,generated_history=True,
        visual_conditioning='Same frozen base-question-conditioned native SAMA tokens in both arms; detector context enters the language prompt only.',
        training_performed=False,test_used=False,production_approved=False,
        scope='Post-hoc development diagnostic on seven selected validation clips; not independent accuracy evidence.')
    OUT.mkdir(exist_ok=True);p=OUT/'manifest.json'
    if p.exists() and read(p)!=design:raise ValueError('Existing dialogue experiment differs; create a new version.')
    save_json(p,design);preflight()
    print(json.dumps(dict(ready=True,videos=len(chosen),conversations=len(chosen)*2,fresh_replies=len(chosen)*6)))


def preflight(root=OUT):
    available,hints,chosen=inputs();manifest=read(root/'manifest.json')
    if manifest['schema']!='sama-detector-guided-dialogue-v1' or manifest['video_ids']!=chosen:
        raise ValueError('Dialogue experiment design changed.')
    for path,expected in manifest['input_sha256'].items():
        if digest(path)!=expected:raise ValueError('Dialogue input changed: '+path)
    if manifest['predicted_hints']!={key:hints[key] for key in chosen}:raise ValueError('Predicted hints changed.')
    if manifest['prompt_context']!={key:model_context(hints[key]) for key in chosen}:raise ValueError('Model context wording changed.')
    return manifest,available,hints


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.prepare_only:prepare();return
    manifest,available,hints=preflight();signature=digest(OUT/'manifest.json')
    if os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()):raise ValueError('Use the guarded --detector-dialogue controller.')
    from run_8b_finetuning import fans_ready
    from resume_work import gpu_readings
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or not fans_ready():raise ValueError('GPU 1 and fan targets at 100% are required.')
    gpu_readings(200)
    import torch
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import build_item
    from run_sama import load_runtime,parse_args
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    if torch.cuda.device_count()!=1:raise ValueError('Only one GPU may be visible.')
    torch.set_num_threads(2);torch.manual_seed(20261201);engine.ROOT=OUT
    engine.progress('Loading V6 for matched model-guided dialogue')
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','96']))
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    token=model.img_context_token_id;eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    language=engine.language_only(model,target_modules=['wqkv','wo','w1','w2','w3']);del model;gc.collect();torch.cuda.empty_cache()
    state=set_peft_model_state_dict(language,load_file(str(v6.STORAGE/'adapter/adapter_model.safetensors')))
    if state.unexpected_keys or any('lora_' in k for k in state.missing_keys):raise ValueError('Incomplete V6 adapter.')
    language.requires_grad_(False);language.eval();records=[]
    for arm in ARMS:
        for index,key in enumerate(manifest['video_ids'],1):
            path=OUT/(arm+'_'+key.replace('.','_')+'.json')
            if path.exists():
                saved=read(path)
                if saved['manifest_sha256']!=signature:raise ValueError('Stale dialogue output.')
                records.append(saved);continue
            row=available[key];history=[];turns=[]
            for turn,question in enumerate(QUESTIONS):
                engine.progress('Generating matched dialogue',arm=arm,video=key,video_index=index,videos=len(manifest['video_ids']),turn=turn+1)
                cached=torch.load(OLD_FEATURES/(row['id']+f'.turn{turn}.pt'),map_location='cpu')
                if (cached['recipe']!=engine.RECIPE or cached['source_sha256']!=row['source_video_sha256'] or cached['question']!=question):
                    raise ValueError('Native feature cache does not match the generic question.')
                source=inference_row(row,turn,hints[key] if arm==ARMS[1] else None);h=history[:]
                while True:
                    item=build_item(metadata,tokenizer,source,turn,cached['visual'],'',history_override=h)
                    if item['prefix_length']<=1888:break
                    if not h:raise ValueError('Context exceeds the tested memory budget.')
                    h=h[2:]
                n=item['prefix_length'];item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
                started=time.monotonic()
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                    values,_=engine.embeddings(language,item,token)
                    generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                        max_new_tokens=96,do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
                    answer=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
                if not answer:raise ValueError('Empty SAMA response.')
                turns.append(dict(question=question,model_output=answer,prompt_question=source['messages'][2*turn]['content'],
                    generated_history_messages_supplied=len(h),input_tokens=n,output_tokens=int(generated.shape[-1]),
                    seconds=round(time.monotonic()-started,3),cached_language_response=False))
                history.extend([dict(role='user',content=question),dict(role='assistant',content=answer)])
                del cached,item,values,generated
            saved=dict(video_id=key,arm=arm,manifest_sha256=signature,source_sha256=row['source_video_sha256'],turns=turns,
                model='SAMA 8B with V6 adapter',adapter_sha256=manifest['input_sha256'][str(v6.STORAGE/'adapter/adapter_model.safetensors')],
                generated_history=True,reference_answers_supplied=False,detector_hint=hints[key] if arm==ARMS[1] else None)
            save_json(path,saved);records.append(saved)
    save_json(OUT/'results.json',dict(technical_checks_passed=True,manifest_sha256=signature,conversations=records,
        videos=len(manifest['video_ids']),arms=list(ARMS),fresh_language_replies=sum(len(r['turns']) for r in records),
        training_performed=False,test_used=False,production_approved=False,manual_factual_review_required=True,
        groundtruth_answers_in_generation=False,scope=manifest['scope']))
    esc=lambda x:html.escape(str(x));body=[]
    for key in manifest['video_ids']:
        pairs={r['arm']:r for r in records if r['video_id']==key}
        body.append('<h2>Video '+esc(key)+'</h2><p>Model-only context: '+esc(json.dumps(hints[key]))+'</p><table><tr><th>Question</th><th>Original V6</th><th>V6 with detector estimates</th></tr>')
        for t,q in enumerate(QUESTIONS):body.append('<tr><td>'+esc(q)+'</td>'+''.join('<td>'+esc(pairs[a]['turns'][t]['model_output'])+'</td>' for a in ARMS)+'</tr>')
        body.append('</table>')
    page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Matched SAMA dialogue comparison</title><style>body{font:16px system-ui;max-width:1250px;margin:35px auto;padding:0 20px;line-height:1.6}td,th{border:1px solid #ccd;padding:12px;vertical-align:top;width:40%}table{border-collapse:collapse;width:100%}aside{background:#fff2cf;padding:16px}</style><h1>Matched SAMA multi-turn comparison</h1><aside>All answers are fresh SAMA model generations with each arm's own generated history. Detector estimates are model predictions, not ground truth. Seven selected reused validation clips do not establish independent accuracy. No training or SHAHEEN update occurred.</aside>'''+''.join(body)
    (OUT/'report.html').write_text(page)
    engine.progress('Matched dialogue experiment complete',fresh_replies=sum(len(r['turns']) for r in records),production_approved=False)


if __name__=='__main__':main()
