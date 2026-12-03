"""Train paired visual histories on six reviewed clips, holding back the diagnostic swaps."""
import argparse
import fcntl
import random
import time
from pathlib import Path

import reviewed_pilot_contract as old
from reviewed_pilot_train import data_for_training, supervised_loss
from test_sama_videos import save_json

OUT = old.SDP / 'SDP-sama/reviewed_8b_history_repair_v1'
STORE = old.STORE.parent / 'SAMA_8B_REVIEWED_HISTORY_REPAIR_V1'
PARENT_SHA = '393f60b0a2eb55801fbf1219a028b8284feba97cd162d4f8261fa6f96a212287'


def pair_plan(ids):
    groups = [ids[:3], ids[3:]]
    plan = {}
    for g, group in enumerate(groups):
        other = groups[1-g]
        for i, host in enumerate(group):
            a,b = (i+1)%3,(i+2)%3
            plan[host] = dict(train_pairs=[[host, other[a]], [group[a], other[b]]],
                              primary=other[i], same_group=group[b])
    return plan


def design():
    base = old.preflight()
    parent = old.read(old.OUT/'train.json')
    raw = old.OUT/'candidate_raw.json'
    if (old.digest(Path(parent['adapter'])/'adapter_model.safetensors') != PARENT_SHA
            or old.digest(raw) != old.read(old.OUT/'completion.json')['reviewed_response_hashes'][raw.name]
            or not old.read(old.OUT/'replay.json')['passed']):
        raise ValueError('Parent adapter, generated history or parity record changed.')
    plan = pair_plan(list(old.IDS))
    for vid, entry in plan.items():
        used = {v for pair in entry['train_pairs'] for v in pair}
        if len(used)!=4 or used & {entry['primary'],entry['same_group']} or set(old.IDS)-used != {entry['primary'],entry['same_group']}:
            raise ValueError('Diagnostic swap leaked into the training schedule.')
    return dict(cases=base['cases'],parent_adapter=parent['adapter'],parent_sha256=PARENT_SHA,
        parent_design=old.signature(),parent_raw_sha256=old.digest(raw),reviews_sha256=old.digest(old.REVIEW),
        pair_plan=plan,epochs=4,updates_per_epoch=27,examples_per_epoch=54,learning_rate=0.000085,seed=7210,
        evaluation='Six original cross-group swaps and six withheld same-group combinations. All videos are training sources. Compare the original and candidate with identical frozen histories, plus fresh candidate history and an alternate follow-up.',
        gate='All six IDs and standalone types correct; all six original swaps supported under both frozen and fresh history; coherent four-turn conversations; zero normal accusations. Report additional controls separately.',
        training='Initialize the preceding six-video adapter. Each fixed two-pair history occurs with four distinct visual sources, two ordinary and two event clips. Apply loss to the answer about the current clip. Also rehearse scene, actor, follow-up and ID and train standalone type answers.',
        checkpoint_selection='Final adapter after four passes. No interim swap selection.')


def preflight():
    d=design()
    if old.read(OUT/'design.json')!=d:
        raise ValueError('Prepared experiment is stale.')
    return d


def schedule(d,epoch):
    rng=random.Random(d['seed']+epoch)
    groups=[]
    for host,entry in d['pair_plan'].items():
        for left,right in entry['train_pairs']:
            groups.append([(left,'type',host),(right,'type',host)])
    retained=['id','scene','actor','follow','standalone']
    normal=[(v,t,None) for v in old.IDS[:3] for t in retained]
    event=[(v,t,None) for v in old.IDS[3:] for t in retained]
    rng.shuffle(normal);rng.shuffle(event)
    groups.extend([l,r] for l,r in zip(normal,event))
    rng.shuffle(groups)
    return groups


def load_weights(language,state):
    from peft import set_peft_model_state_dict
    loaded=set_peft_model_state_dict(language,state)
    if loaded.unexpected_keys or any('lora_' in k for k in loaded.missing_keys):
        raise ValueError('Incomplete adapter state.')


def train(d,model,tok):
    import torch
    import finetune_sama_8b as engine
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from finetune_8b_v2_pilot import category_menu
    from pilot_8b_v8 import LORA_TARGETS
    meta=old.metadata(model)
    menu=category_menu()
    examples=data_for_training(d)
    parent=old.read(old.OUT/'candidate_raw.json')['cases']
    histories={v:r['turns'][2]['history'] for v,r in parent.items()}
    for h in histories.values():
        old.history_contract(old.CATEGORY,h)
        if len(h)!=4:raise ValueError('Expected two complete generated history pairs.')
    language=engine.language_only(model,target_modules=LORA_TARGETS)
    load_weights(language,load_file(str(Path(d['parent_adapter'])/'adapter_model.safetensors')))
    torch.manual_seed(d['seed']);language.train()
    params=[p for p in language.parameters() if p.requires_grad]
    if any('lora_' not in n for n,p in language.named_parameters() if p.requires_grad):
        raise ValueError('Unexpected trainable parameter.')
    probe=next(p for n,p in language.named_parameters() if 'lora_B' in n and p.requires_grad)
    before=probe.detach().clone()
    opt=torch.optim.AdamW(params,lr=d['learning_rate'],weight_decay=.01)
    scaler=torch.cuda.amp.GradScaler(init_scale=16)
    restart=STORE/'resume.pt'; epochs=[]; sha=old.digest(OUT/'design.json')
    if restart.exists():
        state=torch.load(restart,map_location='cpu',weights_only=True)
        if state['design']!=sha:raise ValueError('Cannot resume a different experiment.')
        load_weights(language,state['adapter']);opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler']);torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        epochs=state['epochs'];del state
    for epoch in range(len(epochs),d['epochs']):
        losses={}; start=time.monotonic()
        for step,group in enumerate(schedule(d,epoch),1):
            engine.progress('Training paired histories',epoch=epoch+1,epochs=d['epochs'],step=step,steps=d['updates_per_epoch'])
            for attempt in range(8):
                opt.zero_grad(set_to_none=True);batch=[]
                for vid,task,host in group:
                    q,kind,answer,h,visual=examples[vid,'type' if task=='standalone' else task]
                    if task=='type':
                        h=histories[host]
                    elif task=='standalone':
                        h=[]
                    loss=supervised_loss(language,meta,tok,q,kind,answer,h,visual,menu)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite supervised loss.')
                    label=('paired_other' if host!=vid else 'paired_own') if task=='type' else task
                    batch.append((label,float(loss.detach())));scaler.scale(loss/len(group)).backward()
                    del loss
                scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,1.)
                scaler.step(opt);scaler.update()
                if torch.isfinite(norm):break
            else:raise RuntimeError('No finite gradients for this update.')
            for t,value in batch:losses.setdefault(t,[]).append(value)
        epochs.append(dict(epoch=epoch+1,mean_loss={t:sum(v)/len(v) for t,v in losses.items()},
                           examples=sum(map(len,losses.values())),seconds=round(time.monotonic()-start,1)))
        tmp=restart.with_suffix('.partial')
        torch.save(dict(design=sha,adapter={k:v.cpu() for k,v in get_peft_model_state_dict(language).items()},
                        optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),epochs=epochs),tmp)
        tmp.replace(restart);save_json(OUT/'epochs.json',epochs)
    delta=float((probe.detach()-before).abs().sum())
    if delta<=0:raise ValueError('Expected an adapter weight change.')
    dest=STORE/'adapter'
    engine.save_adapter(language,dest)
    return dict(epochs=epochs,updates=len(epochs)*d['updates_per_epoch'],examples=sum(e['examples'] for e in epochs),
                adapter=str(dest),adapter_sha256=old.digest(dest/'adapter_model.safetensors'),weight_change_l1=delta)


def evaluate(d,model,tok):
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    from safetensors.torch import load_file
    trained=old.read(OUT/'train.json')
    if trained['adapter_sha256']!=old.digest(Path(trained['adapter'])/'adapter_model.safetensors'):
        raise ValueError('Trained adapter changed.')
    cases={r['video_id']:r for r in d['cases']}
    previous=old.read(old.OUT/'candidate_raw.json')
    menu=category_menu();meta=old.metadata(model)
    language=old.language_eval(model,d['parent_adapter'])
    def generate(vid,question,history=(),kind='chat'):
        return old.cached_generate(language,meta,tok,question,old.load_visual(cases[vid],question,kind),menu,kind,history)
    sha=old.digest(OUT/'design.json')
    for variant in ('parent','repair'):
        if variant=='repair':
            load_weights(language,load_file(str(Path(trained['adapter'])/'adapter_model.safetensors')))
        path=OUT/(variant+'_raw.json')
        checksum=d['parent_sha256'] if variant=='parent' else trained['adapter_sha256']
        run=old.read(path) if path.exists() else dict(cases={},controls={},design=sha,adapter_sha256=checksum)
        if run['design']!=sha or run['adapter_sha256']!=checksum:raise ValueError('Stale generation record.')
        for vid,case in cases.items():
            if vid in run['cases']:continue
            engine.progress('Generating four-turn dialogues',variant=variant,video=vid)
            if variant=='parent':
                run['cases'][vid]=previous['cases'][vid]
            else:
                item=dict(category=generate(vid,old.CATEGORY,kind='id'),turns=[]);h=[]
                for q in case['questions']:
                    a=generate(vid,q,h);item['turns'].append(a)
                    h.extend([dict(role='user',content=q),dict(role='assistant',content=a['text'])])
                item['direct_type']=generate(vid,old.CATEGORY)
                run['cases'][vid]=item
            save_json(path,run)
        for host,entry in d['pair_plan'].items():
            if host in run['controls']:continue
            engine.progress('Testing held-back history and video combinations',variant=variant,host=host)
            frozen=previous['cases'][host]['turns'][2];current=run['cases'][host]['turns'][2]
            primary=entry['primary'];same=entry['same_group']
            result={}
            for arm,vid,q,context in [('fixed',primary,old.CATEGORY,frozen),('fresh',primary,old.CATEGORY,current),
                                       ('same_group',same,old.CATEGORY,frozen),('rephrased',primary,old.FOLLOW,frozen)]:
                if variant=='parent' and arm=='fixed':
                    pred=previous['swaps'][host]['followup']
                    if previous['swaps'][host]['donor']!=vid:raise ValueError('Parent swap donor mismatch.')
                elif arm=='fresh' and current['history']==frozen['history']:
                    pred=result['fixed']['reply']
                else:pred=generate(vid,q,context['history'])
                if pred['history']!=context['history'] or pred['question']!=q:raise ValueError('Swap text changed.')
                if q==old.CATEGORY and pred['prompt_sha']!=context['prompt_sha']:raise ValueError('Swap prefix mismatch.')
                result[arm]=dict(video=vid,reply=pred)
            identity=(previous['swaps'][host]['category'] if variant=='parent' else
                      generate(primary,old.CATEGORY,kind='id'))
            if (identity['prompt_sha']!=run['cases'][host]['category']['prompt_sha']
                    or identity['tokens']!=run['cases'][primary]['category']['tokens']):
                raise ValueError('Constrained ID swap did not reproduce the donor input/output contract.')
            result['category']=dict(video=primary,reply=identity)
            run['controls'][host]=result;save_json(path,run)
    return dict(cases=6,paired_controls_per_model=24,historical_parent_cases_reused=True,
                original_parent_swaps_reused=True,distinct_history_regenerated_when_needed=True)


def controller():
    import run_8b_finetuning as guard
    preflight();guard.ROOT=OUT
    sha=old.digest(OUT/'design.json')
    with (old.LOGS/'.8b_finetuning.lock').open('a') as once,(old.LOGS/'.pipeline.lock').open('a') as pipeline:
        fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(pipeline,fcntl.LOCK_EX)
        for stage in ('train','evaluate'):
            result=OUT/(stage+'.json')
            if result.exists() and old.read(result).get('completed') and old.read(result)['design']==sha:continue
            deadline=time.monotonic()+60
            while not guard.fans_ready():
                if time.monotonic()>deadline:raise RuntimeError('Waiting for full training fans timed out.')
                time.sleep(1)
            guard.run([guard.PYTHON,'-u',str(Path(__file__).resolve()),stage],'Six-video history repair · '+stage)
            if not old.read(result)['completed']:raise ValueError('Incomplete '+stage)
        guard.status('Six-video history repair evaluation complete')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','run','train','evaluate'])
    stage=ap.parse_args().stage
    if stage=='prepare':
        OUT.mkdir(exist_ok=True);STORE.mkdir(exist_ok=True)
        if (OUT/'design.json').exists():preflight()
        else:save_json(OUT/'design.json',design())
    elif stage=='run':controller()
    else:
        d=preflight();model,tok=old.setup()
        import torch
        import finetune_sama_8b as engine
        engine.ROOT=OUT
        result=(train if stage=='train' else evaluate)(d,model,tok)
        result.update(completed=True,design=old.digest(OUT/'design.json'),peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
        save_json(OUT/(stage+'.json'),result)
