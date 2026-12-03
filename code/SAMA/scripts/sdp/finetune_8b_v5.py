#!/usr/bin/env python3
"""Guarded reviewed V5 pilot; CPU preflight precedes every GPU stage."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

from prepare_8b_v5 import OUT
from v5_schedule import schedule, coverage
from resume_work import SDP, GPU_UUID

STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V5')


def read(path):return json.loads(path.read_text())


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def generation_row(row):
    value=copy.deepcopy(row)
    for message in value['messages']:
        if message['role']=='assistant':message['content']=''
    return value


def require_controller():
    if os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()):
        raise ValueError('Launch V5 GPU stages through the guarded run_8b_finetuning.py --v5 controller.')


def preflight(root=OUT):
    summary=read(root/'data_summary.json')
    if not summary.get('dataset_prepared'):
        raise ValueError('V5 needs saved reviewed dialogue before GPU work: '+' '.join(summary.get('readiness_reasons',[])))
    if summary.get('schema')!='sama-8b-v5-reviewed-task-complete':raise ValueError('Unexpected V5 input schema.')
    data={}
    for split in ('train','validation'):
        path=root/(split+'.jsonl')
        if digest(path)!=summary['source_fingerprints'][split]:raise ValueError('Prepared V5 data changed: '+split)
        data[split]=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not data[split]:raise ValueError('Empty reviewed '+split+' split.')
        for row in data[split]:
            if (row.get('annotation_source')!='saved_reviewer_dialogue' or row.get('evidence_basis')!='visible'
                    or row.get('split')!=split or row.get('reference_assistant_answers_used') is not False):
                raise ValueError('V5 supervision is not a reviewed visible source.')
            if digest(Path(row['video']))!=row['source_video_sha256']:raise ValueError('Reviewed source bytes changed.')
    if {r['source_video_sha256'] for r in data['train']}&{r['source_video_sha256'] for r in data['validation']}:
        raise ValueError('V5 training and validation source overlap.')
    # Verify the fixed split assignments again, independently of exported tags.
    for split,rs in data.items():
        allowed={json.loads(line)['source_video_sha256'] for line in
            (SDP/'SDP-sama/multiturn_8b_v2'/(split+'.jsonl')).read_text().splitlines() if line.strip()}
        if not {r['source_video_sha256'] for r in rs}<=allowed:raise ValueError('V5 source left its original split.')
    classification=[r for r in data['train'] if r['category_training_eligible']]
    steps=summary['planned_optimizer_steps']
    plan=schedule(classification,data['train'],steps,turns=range(4),classification_slots=1)
    cov=coverage(plan,summary['first_evaluation_step'],classification,data['train'],range(4))
    if not cov['complete']:raise ValueError('Not all tasks appear before checkpoint selection.')
    return summary,data,plan,cov


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['check','cache','train'],required=True)
    args=parser.parse_args()
    try:summary,data,planned,cov=preflight()
    except ValueError as exc:
        if args.stage!='check':raise
        print(json.dumps(dict(ready=False,reason=str(exc),gpu_used=False,training_started=False),indent=2))
        raise SystemExit(2)
    if args.stage=='check':
        print(json.dumps(dict(ready=True,coverage=cov,gpu_used=False,production_approved=False),indent=2));return
    # Fail before torch/model loading unless the existing guarded controller is ready.
    require_controller()
    from run_8b_finetuning import fans_ready
    from resume_work import gpu_readings
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID:raise ValueError('Physical GPU 1 must be the only visible GPU.')
    if not fans_ready():raise ValueError('GPU 1 fan targets must be 100% before V5 GPU work.')
    gpu_readings(200)
    import torch
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import build_item,category_menu
    from run_sama import load_runtime,parse_args
    from test_sama_videos import save_json
    if torch.cuda.device_count()!=1:raise ValueError('Only one GPU may be used.')
    torch.set_num_threads(2);random.seed(20261201);torch.manual_seed(20261201)
    STORAGE.mkdir(parents=True,exist_ok=True);engine.ROOT=OUT;engine.STORAGE=STORAGE
    design=dict(schema='sama-8b-v5-reviewed-pilot',prepared_sha256=digest(OUT/'data_summary.json'),
        source_fingerprints=summary['source_fingerprints'],recipe=engine.RECIPE,
        base_revision=read(engine.MODEL/'weights_manifest.json')['revision'],
        learning_rate=3e-5,lora_rank=8,lora_targets=['wqkv','wo','w1','w2','w3'],
        optimizer_steps=summary['planned_optimizer_steps'],first_selection_coverage=cov,
        evaluation_every=summary['first_evaluation_step'],reference_history_in_training=False,
        generated_history_training_available=False,reference_history_in_generation=False,
        checkpoint_selection='Reviewed natural-answer validation token loss after complete task exposure; generated conversations require manual assessment.',
        automatic_quality_approval=False,temporal_localization_trained=False)
    design_path=OUT/'pilot_design.json'
    if design_path.exists() and read(design_path)!=design:raise ValueError('V5 design changed; create a new experiment version.')
    save_json(design_path,design)
    if args.stage=='train':
        cache=read(OUT/'cache_result.json')
        if not cache.get('passed') or cache.get('design_sha256')!=digest(design_path):raise ValueError('Prepare the matching V5 visual cache first.')
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','64']))
    if args.stage=='cache':
        engine.prepare_cache(model,tokenizer,data['train']+data['validation'])
        save_json(OUT/'cache_result.json',dict(passed=True,design_sha256=digest(design_path),
            recipe=engine.RECIPE,sources=len(data['train'])+len(data['validation']),question_types=4));return
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    menu=category_menu();eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    def load_item(row,turn,history=None,generation=False):
        cached=torch.load(STORAGE/'features'/(row['id']+f'.turn{2 if turn==-1 else turn}.pt'),map_location='cpu')
        question=row['messages'][2*(2 if turn==-1 else turn)]['content'].replace('<video>\n','')
        if cached['recipe']!=engine.RECIPE or cached['source_sha256']!=row['source_video_sha256'] or cached['question']!=question:
            raise ValueError('Stale or mismatched V5 feature cache.')
        return build_item(metadata,tokenizer,generation_row(row) if generation else row,turn,
            cached['visual'],menu,history_override=history or [])
    def conversations(language,examples,context_token,step):
        language.eval();results=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for row in data['validation']:
                history=[];turns=[]
                for turn in range(4):
                    item=load_item(row,turn,history,generation=True);n=item['prefix_length']
                    item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
                    values,_=engine.embeddings(language,item,context_token)
                    generated=language.generate(inputs_embeds=values,
                        attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                        max_new_tokens=64,do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,
                        eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
                    answer=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
                    question=row['messages'][turn*2]['content'].replace('<video>\n','')
                    turns.append(dict(question=question,answer=answer))
                    history.extend([dict(role='user',content=question),dict(role='assistant',content=answer)])
                    del values,generated
                results.append(dict(video_id=row['video_id'],turns=turns,generated_history=True,reference_answers_supplied=False))
        save_json(OUT/f'conversations_step_{step:04d}.json',dict(scope='Reviewed development validation; manual factual grading required.',
            conversations=results,automatic_quality_approval=False))
        language.train()
        return dict(score=0,quality_scored=False,selection='Constant score; token loss chooses a research checkpoint, never approval.')
    original=engine.language_only
    engine.language_only=lambda m:original(m,target_modules=design['lora_targets'])
    engine.load_example=load_item;engine.training_examples=lambda _:planned
    engine.validation_examples=lambda rows:[(r,t) for r in rows for t in range(4)]
    engine.quality_hook=conversations
    engine.train(SimpleNamespace(stage='train',max_steps=design['optimizer_steps'],accumulation=4,
        learning_rate=design['learning_rate'],shuffle_examples=False,eval_every=design['evaluation_every'],
        checkpoint_every=8,early_stopping_patience=0),model,tokenizer,data['train'],data['validation'])
    save_json(OUT/'quality_review.json',dict(passed=False,review_required=True,
        reason='Review generated conversations, masks and independent event metrics before any model promotion.',
        production_approved=False,temporal_localization_trained=False))


if __name__=='__main__':main()
