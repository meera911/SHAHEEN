"""Single-GPU shoulder-use fine-tuning with source-separated comparison panels."""
import argparse
import fcntl
import hashlib
import random
import time
from pathlib import Path

import evaluate_reviewed_transfer as transfer
import reviewed_history_repair as repair
import reviewed_pilot_contract as p
from reviewed_pilot_train import data_for_training, supervised_loss
from test_sama_videos import save_json

OUT = p.SDP/'SDP-sama/shoulder_multiturn_8b_v1'
STORE = p.STORE.parent/'SAMA_8B_SHOULDER_MULTITURN_V1'
TRACKING = Path('/media/basit/Backup Plus/Tracking Dataset')
TYPE, SCENE, ACTOR = p.CATEGORY, p.SCENE, transfer.ACTOR
EDGE = 'Does a vehicle drive on the marked left shoulder in this interval?'
HIST = repair.OUT/'repair_raw.json'
EXTERNAL = {
    'UAV-car6': ('UAV123/data_seq/UAV123/car6', 6),
    'UAV-car10': ('UAV123/data_seq/UAV123/car10', 6),
    'OTB-Car4': ('OTB100/Car4/img', 4),
    'OTB-Car24': ('OTB100/Car24/img', 4),
    'LaSOT-car17': ('LaSOT/LaSOTBenchmark/car/car-17/img', 8),
}
LABELS = {
    '5.3': ('A light vehicle passes queued traffic on the paved strip left of the yellow edge line.',
            'The light vehicle to the left of the queue.', 'The vehicle overtakes traffic on the hard shoulder.'),
    '5.6': ('A light SUV moves along the paved shoulder to the left of the traffic lane and passes vehicles.',
            'The light SUV outside the solid white edge line.', 'Overtaking from the hard shoulder.'),
    '5.9': ('Near the start, a light vehicle moves along the left shoulder beyond the yellow line.',
            'The light vehicle between the yellow edge line and the barrier.', 'The vehicle uses the hard shoulder to pass traffic.'),
    'UAV-car6': ('A light car follows the marked lane on a straight road lined with palms.',
            'The light car ahead of the camera.', 'No traffic violation is apparent. The car stays in its lane.'),
    'UAV-car10': ('Vehicles travel along a straight paved road between palms and open ground.',
            'The vehicles moving along the paved roadway.', 'No traffic violation is apparent in this interval.'),
}
HOLD = ('5.7','5.10','5.11','OTB-Car4','OTB-Car24','LaSOT-car17')


def design():
    import numpy as np
    selected = p.read(transfer.OUT/'training_examples.json')['examples']
    parent = p.read(repair.OUT/'train.json')
    if p.digest(Path(parent['adapter'])/'adapter_model.safetensors') != transfer.REPAIR_SHA:
        raise ValueError('Parent weights changed')
    rows = {r['video_id']:r for r in p.rows(transfer.TEMPORAL/'train.jsonl')}
    def footage(vid):
        if vid in EXTERNAL:
            sub,width = EXTERNAL[vid]
            folder = TRACKING/sub
            files = [folder/(str(i).zfill(width)+'.jpg') for i in range(1,92)]
            sha = hashlib.sha256(''.join(p.digest(f) for f in files).encode()).hexdigest()
            return dict(key=vid,video_id=vid,source=str(folder),sha=sha,digits=width,frames=91,first=0,category=None,event=False)
        r=rows[vid]
        if p.digest(Path(r['video']))!=r['source_video_sha256']:
            raise ValueError('Source changed '+vid)
        return dict(key=vid,video_id=vid,source=r['video'],sha=r['source_video_sha256'],frames=r['frame_count'],
                    first=0,category=r['class_id'],event=r['has_violation'])
    train = {key:dict(footage(key),targets=list(v)) for key,v in LABELS.items()}
    for ref in selected:
        parent_case=train[ref['video_id']]
        if ref['source_sha256'] != parent_case['sha']:raise ValueError('Reviewed interval changed')
        start,end=ref['start_frame'],ref['end_frame_inclusive']
        key=ref['video_id']+'@'+str(start)
        train[key]=dict(parent_case,key=key,first=start,frames=end-start+1,edge_answer=ref['answer'],edge_used=ref['shoulder_use_visible'])
    reserve=[footage(v) for v in HOLD]
    regression=[dict(row,key=row['video_id'],first=0) for row in p.read(transfer.OUT/'design.json')['cases']]
    previously={r['source_video_sha256'] for r in p.rows(transfer.V6/'train.jsonl')}|{r['sha'] for r in p.preflight()['cases']}
    used=previously|{r['sha'] for r in train.values()}
    comparison=[r['sha'] for r in reserve+regression]
    if len(set(comparison))!=len(comparison) or used.intersection(comparison):raise ValueError('Comparison source overlap')
    if set(train).intersection(HOLD) or any(x['frames']<1 for x in train.values()):raise ValueError('Invalid panels')
    return dict(train=train, reserve=reserve, regression=regression,parent=parent['adapter'],parent_sha=transfer.REPAIR_SHA,
                previous_training=p.signature(),parent_generations=p.digest(HIST),original_transfer=p.digest(transfer.OUT/'repair_raw.json'),
                examples_sha=p.digest(transfer.OUT/'training_examples.json'),seed=12383,epochs=2,learning_rate=0.000045,
                selection='Final weights after two epochs. The three SDP reserve clips have historical train assignments, but no gradient exposure in V6 or its descendants. They were used in earlier project audits. OTB and LaSOT intervals are newly introduced to this project. No file or case ID overlap. Base-model pretraining and common cameras cannot be ruled out. Both UAV clips are one acquisition family and appear only on the training side.',
                evaluation='Six reserved clips plus the prior eleven-clip regression. Evaluate direct category meaning, three-turn generated dialogue and false accusations. Constrained catalog IDs are scored only on SDP. Compare fixed parent histories on the original six swaps. Distinguish narrow shoulder use on time windows from a catalog-level finding on a whole video.',
                gate='Direct shoulder recall must improve on the three reserved positives and the three historical positives. Normal false accusations must not increase in either panel in direct or dialogue mode. Preserve correct contextual categories to within one clip per panel and at least five original swaps. These are research advancement checks, not release criteria.')


def read_design():
    d=p.read(OUT/'design.json')
    if design()!=d:raise ValueError('Experiment inputs changed')
    return d


def feature_file(case):
    return STORE/'features'/(case['key']+'.pt')


def encode(model,case,*,out=OUT,store=STORE):
    import torch
    from PIL import Image
    from run_sama import read_frames
    path=store/'features'/(case['key']+'.pt'); sha=p.digest(out/'design.json')
    if path.exists():
        entry=torch.load(path,map_location='cpu',weights_only=True)
        if entry['design']!=sha or entry['source']!=case['sha']:raise ValueError('Stale vision cache')
        return entry['visuals']
    indices=[case['first']+i for i in p.split_indices(case['frames'])]
    if 'digits' in case:
        ims=[]
        for i in indices:
            with Image.open(Path(case['source'])/(str(i+1).zfill(case['digits'])+'.jpg')) as im:ims.append(im.convert('RGB'))
    else:
        ims=read_frames(case['source'],indices)
    questions=[EDGE] if 'edge_answer' in case else [SCENE,ACTOR,TYPE]
    visuals=transfer.features(model,case,images=ims,chat_questions=questions)
    tmp=path.with_suffix('.partial')
    torch.save(dict(design=sha,source=case['sha'],visuals=visuals),tmp);tmp.replace(path)
    return visuals


def pair(question,answer):
    return [dict(role='user',content=question),dict(role='assistant',content=answer)]


def warmup(d,model,tok):
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    meta=p.metadata(model);menu=category_menu()
    bank={}
    for k,c in d['train'].items():
        engine.progress('Encoding training footage',video=k);bank[k]=encode(model,c)
    lang=p.language_eval(model,d['parent'])
    histories={}
    for k in LABELS:
        h=[]
        for q in [SCENE,ACTOR]:
            a=p.cached_generate(lang,meta,tok,q,bank[k]['chat',q],menu,'chat',h)
            h=h+pair(q,a['text'])
        histories[k]=h
    save_json(OUT/'train_histories.json',histories)


def training_groups(d):
    import torch
    tracked=p.preflight()['cases']
    old=data_for_training(dict(cases=tracked))
    base=p.read(HIST)['cases']
    histories={k:v['turns'][2]['history'] for k,v in base.items()}
    histories.update(p.read(OUT/'train_histories.json'))
    bank={}
    sig=p.digest(OUT/'design.json')
    for k,c in d['train'].items():
        entry=torch.load(feature_file(c),map_location='cpu',weights_only=True)
        if entry['design']!=sig or entry['source']!=c['sha']:raise ValueError('Training cache mismatch')
        bank[k]=entry['visuals']
    groups=[]
    def get(k,q,task,h=None):
        if k in bank:
            c=d['train'][k]
            ans=c['edge_answer'] if q==EDGE else (c['category'] if task=='id' else c['targets'][{SCENE:0,ACTOR:1,TYPE:2}[q]])
            kind='id' if task=='id' else 'chat'
            return q,kind,ans,h or [],bank[k][kind,q]
        oq,kind,ans,oh,vis=old[k,task]
        if oq!=q:raise ValueError('Replay prompt mismatch')
        return q,kind,ans,oh if h is None else h,vis
    positives=['5.3','5.6','5.9','5.2']
    negatives=['18.4','UAV-car6','18.5','UAV-car10']
    for i,(pos,neg) in enumerate(zip(positives,negatives)):
        for q,task in [(TYPE,'type'),(SCENE,'scene'),(ACTOR,'actor')]:
            group=[]
            for k in [pos,neg]:
                h=(histories[k][:2] if task=='actor' else [])
                group.append(get(k,q,task,h))
            groups.append(group)
        groups.append([get(k,TYPE,'type',histories[k]) for k in [pos,neg]])
        # Both labels are trained with identical context, keeping only the visual input different.
        context=histories[negatives[(i+1)%len(negatives)] if i%2 else positives[(i+1)%len(positives)]]
        groups.append([get(k,TYPE,'type',context) for k in [pos,neg]])
    for a,b in [('5.3','18.4'),('5.6','18.5'),('5.9','20.1'),('3.2','12.1')]:
        groups.append([get(k,TYPE,'id',[]) for k in [a,b]])
    for a,b in [('5.3@19','5.9@181'),('5.6@33','5.9@181'),('5.9@0','5.9@181')]:
        groups.append([get(k,EDGE,'edge',[]) for k in [a,b]])
    for a,b in [('3.2','20.1'),('12.1','18.4')]:
        groups.append([get(k,TYPE,'type',[]) for k in [a,b]])
        groups.append([get(k,TYPE,'type',histories[k]) for k in [a,b]])
    return groups


def train(d,model,tok):
    return fit_groups(d,model,tok,training_groups(d),out=OUT,store=STORE)


def fit_groups(d,model,tok,groups,*,out,store):
    import torch
    from safetensors.torch import load_file
    from finetune_8b_v2_pilot import category_menu
    from pilot_8b_v8 import LORA_TARGETS
    from peft import get_peft_model_state_dict
    import finetune_sama_8b as engine
    meta=p.metadata(model); menu=category_menu()
    torch.manual_seed(d['seed'])
    lang=engine.language_only(model,target_modules=LORA_TARGETS)
    repair.load_weights(lang,load_file(str(Path(d['parent'])/'adapter_model.safetensors')))
    lang.train()
    params=[v for k,v in lang.named_parameters() if v.requires_grad]
    if any('lora_' not in k for k,v in lang.named_parameters() if v.requires_grad):raise ValueError('Unexpected trainable weights')
    opt=torch.optim.AdamW(params,lr=d['learning_rate'],weight_decay=.01)
    scaler=torch.cuda.amp.GradScaler(init_scale=16)
    statefile=store/'checkpoint.pt'; sig=p.digest(out/'design.json'); epochs=[]
    if statefile.exists():
        state=torch.load(statefile,map_location='cpu',weights_only=True)
        if state['design']!=sig:raise ValueError('Stale checkpoint')
        repair.load_weights(lang,state['adapter']);opt.load_state_dict(state['opt']);scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng']);epochs=state['epochs'];del state
    for epoch in range(len(epochs),d['epochs']):
        order=list(range(len(groups)));random.Random(d['seed']+epoch).shuffle(order)
        losses=[]
        for step,idx in enumerate(order,1):
            engine.progress('Fine-tuning shoulder and multi-turn answers',epoch=epoch+1,epochs=d['epochs'],step=step,steps=len(order))
            for retry in range(8):
                opt.zero_grad(set_to_none=True); batch=[]
                for q,kind,ans,h,vis in groups[idx]:
                    loss=supervised_loss(lang,meta,tok,q,kind,ans,h,vis,menu)
                    if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                    batch.append(float(loss.detach()));scaler.scale(loss/len(groups[idx])).backward();del loss
                scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,1)
                scaler.step(opt);scaler.update()
                if torch.isfinite(norm):break
            else:raise ValueError('Non-finite updates')
            losses.extend(batch)
        epochs.append(dict(epoch=epoch+1,steps=len(groups),examples=len(losses),loss=sum(losses)/len(losses)))
        tmp=statefile.with_suffix('.partial')
        torch.save(dict(design=sig,adapter={k:v.cpu() for k,v in get_peft_model_state_dict(lang).items()},opt=opt.state_dict(),
                        scaler=scaler.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),epochs=epochs),tmp)
        tmp.replace(statefile);save_json(out/'epochs.json',epochs)
    dest=store/'adapter';engine.save_adapter(lang,dest)
    adapter_sha=p.digest(dest/'adapter_model.safetensors')
    if adapter_sha==d['parent_sha']:raise ValueError('No weight change')
    return dict(adapter=str(dest),adapter_sha=adapter_sha,epochs=epochs)


def evaluate(d,model,tok):
    from safetensors.torch import load_file
    from finetune_8b_v2_pilot import category_menu
    import finetune_sama_8b as engine
    meta=p.metadata(model);menu=category_menu()
    for c in d['reserve']+d['regression']:
        engine.progress('Encoding comparison footage',video=c['key']);encode(model,c)
    lang=p.language_eval(model,d['parent']);trained=p.read(OUT/'train.json')
    orig=p.read(transfer.OUT/'repair_raw.json')['cases']
    six={r['video_id']:r for r in p.preflight()['cases']}
    prev=p.read(HIST);sig=p.digest(OUT/'design.json')
    for variant,checksum in [('parent',d['parent_sha']),('candidate',trained['adapter_sha'])]:
        if variant=='candidate':
            path=Path(trained['adapter'])/'adapter_model.safetensors'
            if p.digest(path)!=checksum:raise ValueError('Candidate weights changed')
            repair.load_weights(lang,load_file(str(path)))
        rawpath=OUT/(variant+'_raw.json')
        raw=p.read(rawpath) if rawpath.exists() else dict(design=sig,adapter=checksum,cases={},swaps={},windows={})
        if raw['design']!=sig or raw['adapter']!=checksum:raise ValueError('Stale raw predictions')
        for c in d['reserve']+d['regression']:
            k=c['key']
            if k in raw['cases']:continue
            engine.progress('Testing transfer',variant=variant,video=k)
            if variant=='parent' and k in orig:
                raw['cases'][k]=orig[k]
            else:
                visuals=encode(model,c)
                def gen(q,h=(),kind='chat'):
                    return p.cached_generate(lang,meta,tok,q,visuals[kind,q],menu,kind,h)
                result=dict(direct=gen(TYPE),turns=[])
                if c['category']:result['category']=gen(TYPE,kind='id')
                h=[]
                for q in (SCENE,ACTOR,TYPE):
                    a=gen(q,h);h=h+pair(q,a['text']);result['turns'].append(a)
                raw['cases'][k]=result
            save_json(rawpath,raw)
        for host,control in prev['controls'].items():
            if host in raw['swaps']:continue
            target=control['fixed']['video'];frozen=control['fixed']['reply']
            reply=frozen if variant=='parent' else p.cached_generate(lang,meta,tok,TYPE,p.load_visual(six[target],TYPE,'chat'),menu,'chat',frozen['history'])
            if reply['prompt_sha']!=frozen['prompt_sha']:raise ValueError('History control changed')
            raw['swaps'][host]=dict(target=target,reply=reply);save_json(rawpath,raw)
        for k,c in d['train'].items():
            if 'edge_answer' not in c or k in raw['windows']:continue
            raw['windows'][k]=p.cached_generate(lang,meta,tok,EDGE,encode(model,c)['chat',EDGE],menu,'chat')
            save_json(rawpath,raw)
    return dict(panel=len(d['reserve']),regression=len(d['regression']),swaps=6,windows=4)


def controller(d,*,out=OUT,worker=__file__,name='Shoulder multi-turn pilot',stages=('warmup','train','evaluate')):
    import run_8b_finetuning as guard
    guard.ROOT=out; sig=p.digest(out/'design.json')
    with (p.LOGS/'.8b_finetuning.lock').open('a') as once,(p.LOGS/'.pipeline.lock').open('a') as pipeline:
        fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(pipeline,fcntl.LOCK_EX)
        for stage in stages:
            result=out/(stage+'.json')
            if result.exists() and p.read(result).get('design')==sig and p.read(result).get('completed'):continue
            due=time.monotonic()+60
            while not guard.fans_ready():
                if time.monotonic()>due:raise RuntimeError('Waiting for full GPU 1 fans timed out')
                time.sleep(1)
            guard.run([guard.PYTHON,'-u',str(Path(worker).resolve()),stage],name+' · '+stage)
            if not p.read(result)['completed']:raise ValueError('Stage incomplete')
        guard.status(name+' evaluation complete')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','run','warmup','train','evaluate'])
    stage=ap.parse_args().stage
    if stage=='prepare':
        OUT.mkdir(exist_ok=True);(STORE/'features').mkdir(parents=True,exist_ok=True)
        if (OUT/'design.json').exists():read_design()
        else:save_json(OUT/'design.json',design())
    elif stage=='run':controller(read_design())
    else:
        d=read_design();model,tok=p.setup()
        import torch
        import finetune_sama_8b as engine
        engine.ROOT=OUT
        result={'train':train,'warmup':warmup,'evaluate':evaluate}[stage](d,model,tok) or {}
        result.update(completed=True,design=p.digest(OUT/'design.json'),peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
        save_json(OUT/(stage+'.json'),result)
