#!/usr/bin/env python3
"""Validate old V8 feature candidates and test four bounded optimizer updates."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import prepare_8b_v8 as data
from test_sama_videos import save_json

OUT=data.OUT
STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V8')
RECIPE='native-question-conditioned-visual-tokens-v1-32frames-dense5'
LORA_TARGETS=['wqkv','wo','w1','w2','w3']


def pilot_sources(records):
    if not any(r['has_violation'] for r in records) or not any(not r['has_violation'] for r in records):
        raise ValueError('Memory pilot requires normal and event sources.')
    ordered=sorted(records,key=lambda r:r['id']);selected=[]
    longest_history=max(ordered,key=lambda r:len(json.dumps(r.get('training_history') or {})))
    longest_answer=max(ordered,key=lambda r:len(r['messages'][1]['content']))
    candidates=[longest_history,longest_answer,next(r for r in ordered if not r['has_violation']),next(r for r in ordered if r['has_violation'])]+ordered
    for row in candidates:
        if row not in selected:selected.append(row)
        if len(selected)==4:return selected
    raise ValueError('Four distinct pilot sources are required.')


def visual_only(value,row,turn,dataset_sha=None):
    """Never reuse cached old input_ids, labels or prefix lengths."""
    if (value.get('recipe')!=RECIPE or value.get('source_sha256')!=row['source_video_sha256']
            or value.get('question')!=data.QUESTIONS[turn]):raise ValueError('Feature source, recipe or question mismatch.')
    if dataset_sha is not None and value.get('v8_dataset_sha256')!=dataset_sha:raise ValueError('Stale V8 feature cache.')
    if 'visual' not in value:raise ValueError('Missing native visual tokens.')
    return value['visual']


def feature_path(row,turn):
    if turn==2:return data.FEATURES/f"sama_{row['video_id'].replace('.','_')}.turn2.pt"
    return STORAGE/'features'/f"{row['id']}.turn{turn}.pt"


def audit():
    summary,records,_=data.preflight(verify_videos=True)
    import torch
    torch.set_num_threads(1);files=[]
    for row in records['train']+records['validation']:
        path=feature_path(row,2);value=torch.load(path,map_location='cpu');visual=visual_only(value,row,2)
        indices=sorted(set(round(i*(row['frame_count']-1)/31) for i in range(32)))
        if (visual.dtype!=torch.float16 or tuple(visual.shape)!=(1280+len(indices),4096)
                or not bool(torch.isfinite(visual).all())):raise ValueError('Invalid native visual tensor: '+str(path))
        files.append(dict(path=str(path),sha256=data.digest(path),source_id=row['id'],shape=list(visual.shape)))
        del value,visual
        import finetune_sama_8b as engine
        engine.release_cache([path])
    dataset_sha=data.digest(OUT/'data_summary.json');selected=pilot_sources(records['train'])
    design=dict(schema='sama-8b-v8-four-step-memory-pilot',dataset_sha256=dataset_sha,
        worker_sha256=data.digest(Path(__file__)),initialization='Original SAMA-8B base; fresh LoRA, no V6/V7 adapter weights.',
        original_revision=data.read(data.SDP/'.checkpoints/SAMA_8B/weights_manifest.json')['revision'],
        model_manifest_sha256=data.digest(data.SDP/'.checkpoints/SAMA_8B/weights_manifest.json'),
        selected_source_ids=[r['id'] for r in selected],selected_video_ids=[r['video_id'] for r in selected],
        selection='Four fixed training-only sources including longest generated history, longest target, normal and event examples.',
        optimizer_updates=4,micro_batches_per_update=4,lora_targets=LORA_TARGETS,learning_rate=2e-5,
        max_prefix_tokens=1888,first_full_training_selection_step=summary['first_selection_step'],
        full_training_started=False,quality_approved=False)
    data.save_once(OUT/'pilot_design.json',data.encoded(design))
    audit_value=dict(passed=True,dataset_sha256=dataset_sha,files=files,verified_feature_candidates=len(files),
        old_cached_labels_used=False,old_cached_prompt_tokens_used=False,gpu_used=False)
    data.save_once(OUT/'feature_reuse_audit.json',data.encoded(audit_value))
    print(json.dumps(dict(passed=True,reuse_candidates_verified=len(files),pilot_sources=design['selected_video_ids'],
        new_pilot_features=len(selected)*2,gpu_used=False)))


def preflight(root=OUT):
    summary,records,plan=data.preflight(root)
    design=data.read(root/'pilot_design.json');audit_value=data.read(root/'feature_reuse_audit.json')
    if (design['dataset_sha256']!=data.digest(root/'data_summary.json') or design['worker_sha256']!=data.digest(Path(__file__))
            or design['model_manifest_sha256']!=data.digest(data.SDP/'.checkpoints/SAMA_8B/weights_manifest.json')
            or not audit_value.get('passed') or audit_value['dataset_sha256']!=design['dataset_sha256']):
        raise ValueError('V8 pilot or feature audit changed.')
    if audit_value['verified_feature_candidates']!=summary['train_sources']+summary['validation_sources']:
        raise ValueError('Incomplete old-feature audit.')
    if [r['id'] for r in pilot_sources(records['train'])]!=design['selected_source_ids']:raise ValueError('Pilot source selection changed.')
    return summary,records,design


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=['audit','cache','pilot']);args=parser.parse_args()
    if args.stage=='audit':audit();return
    summary,records,design=preflight()
    from resume_work import GPU_UUID,gpu_readings
    from run_8b_finetuning import fans_ready
    if (os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()) or
            os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or not fans_ready()):raise ValueError('Use guarded --v8-pilot on GPU 1 with full fan targets.')
    gpu_readings(200)
    import torch
    import finetune_sama_8b as engine
    from run_sama import load_runtime,parse_args,read_frames
    from finetune_8b_v2_pilot import build_item,category_menu
    if torch.cuda.device_count()!=1:raise ValueError('Only physical GPU 1 may be visible.')
    torch.set_num_threads(2);engine.ROOT=OUT;engine.STORAGE=STORAGE
    STORAGE.mkdir(exist_ok=True,parents=True);(STORAGE/'features').mkdir(exist_ok=True)
    selected=pilot_sources(records['train']);signature=data.digest(OUT/'data_summary.json')
    engine.progress('Loading SAMA-8B for V8 '+args.stage)
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','80']))
    if args.stage=='cache':
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for number,row in enumerate(selected,1):
                pending=[t for t in (0,1) if not feature_path(row,t).is_file()]
                if not pending:continue
                if data.digest(row['video'])!=row['source_video_sha256']:raise ValueError('Pilot video changed.')
                engine.progress('Caching V8 pilot question features',video=row['video_id'],video_index=number,videos=len(selected))
                indices=sorted(set(round(i*(row['frame_count']-1)/31) for i in range(32)))
                images=read_frames(row['video'],indices)
                pixels=torch.stack([model.transformer(i) for i in images]).to('cuda',dtype=torch.float16)
                features=torch.cat([model.extract_feature(b) for b in pixels.split(2)],dim=0)
                dense=[round(i*(len(indices)-1)/4) for i in range(5)]
                for turn in pending:
                    question=data.QUESTIONS[turn]
                    temporal=model.spatial_temporal_token_generation(features,[[question]],[len(indices)],None,None,None,None,None)
                    visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
                    p=feature_path(row,turn);temp=p.with_suffix('.partial')
                    torch.save(dict(visual=visual.cpu().half(),recipe=RECIPE,source_sha256=row['source_video_sha256'],
                        question=question,v8_dataset_sha256=signature),temp);temp.replace(p);engine.release_cache([p]);del temporal,visual
                del pixels,features,images;gc.collect();torch.cuda.empty_cache()
        save_json(OUT/'pilot_cache_result.json',dict(passed=True,dataset_sha256=signature,feature_files=8,
            peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2),full_cache_complete=False))
        return
    if not data.read(OUT/'pilot_cache_result.json').get('passed'):raise ValueError('Pilot features must be prepared first.')
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    menu=category_menu()
    def load_item(row,task):
        turn=2 if task==-1 else task;p=feature_path(row,turn);cached=torch.load(p,map_location='cpu')
        visual=visual_only(cached,row,turn,signature if turn!=2 else None)
        history=copy.deepcopy(row['training_history']['messages']) if task==1 and row.get('training_history') else []
        while True:
            item=build_item(metadata,tokenizer,row,task,visual,menu,history_override=history)
            if item['prefix_length']<=design['max_prefix_tokens']:break
            if not history:raise ValueError('V8 context exceeds the tested memory budget.')
            history=history[2:]
        # item was rebuilt from the NEW targets. The old cache's labels/input_ids
        # have no path into this return value.
        engine.release_cache([p]);return item
    original=engine.language_only
    engine.language_only=lambda model:original(model,target_modules=LORA_TARGETS)
    engine.load_example=load_item;engine.training_examples=lambda _:[(r,t) for r in selected for t in data.TASKS]
    # Reuse two training-only sources for memory/loss diagnostics. This pilot
    # does not consume validation labels or claim model quality improvement.
    validation=[next(r for r in selected if r['has_violation']),next(r for r in selected if not r['has_violation'])]
    engine.validation_examples=lambda rs:[(r,t) for r in rs for t in (-1,2)]
    engine.quality_hook=None
    engine.train(SimpleNamespace(stage='pilot',max_steps=4,accumulation=4,learning_rate=design['learning_rate'],
        shuffle_examples=False,eval_every=4,checkpoint_every=4,early_stopping_patience=0),
        model,tokenizer,selected,validation)
    p=OUT/'pilot_result.json';result=data.read(p)
    result.update(dataset_sha256=signature,pilot_only=True,full_training_started=False,quality_approved=False,
        validation_scope='Training-only memory/loss diagnostic, not a held-out quality evaluation.')
    save_json(p,result)


if __name__=='__main__':main()
