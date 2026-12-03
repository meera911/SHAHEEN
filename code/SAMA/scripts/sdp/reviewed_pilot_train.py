"""Bounded training fit and paired visual interventions on six reviewed training videos."""
import gc
import random
import sys
import time
from pathlib import Path

import reviewed_pilot_contract as c
from test_sama_videos import save_json


def epoch_schedule(seed,epoch,vids):
    rng=random.Random(seed+epoch)
    normal=[(v,t) for v in vids[:3] for t in c.TASKS]
    event=[(v,t) for v in vids[3:] for t in c.TASKS]
    rng.shuffle(normal);rng.shuffle(event)
    return list(zip(normal,event))


def data_for_training(design):
    refs={r['video_id']:r for r in c.rows(c.REVIEW)}
    result={}
    for case in design['cases']:
        vid=case['video_id'];r=refs[vid]
        messages=[dict(role=m['role'],content=m['content'].removeprefix('<video>\n')) for m in r['reviewed_conversation']]
        for i,task in enumerate(c.TASKS):
            kind='id' if i==0 else 'chat'
            question=c.CATEGORY if i==0 else messages[2*(i-1)]['content']
            answer=r['provided_category'] if i==0 else messages[2*(i-1)+1]['content']
            history=messages[:2*(i-1)] if i else []
            c.history_contract(question,history)
            result[vid,task]=(question,kind,answer,history,c.load_visual(case,question,kind))
    return result


def supervised_loss(language,meta,tok,question,kind,answer,history,visual,menu):
    import torch
    from finetune_sama_8b import embeddings
    from finetune_8b_v3 import allowed_category_tokens
    item=c.prefix_item(meta,tok,question,visual,menu,kind,history,answer)
    values,labels=embeddings(language,item,meta.token)
    with torch.autocast('cuda',dtype=torch.float16):
        kwargs=dict(inputs_embeds=values,attention_mask=torch.ones_like(labels),use_cache=False)
        if kind!='id':return language(**kwargs,labels=labels).loss
        # Supervise actual category choices in the same constrained tree used by SHAHEEN.
        # Deterministic prefix tokens would otherwise dominate this short answer.
        output=language(**kwargs)
        options=[tok.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
        target=tok.encode(answer,add_special_tokens=False);eos=tok.encode(meta.template['SUFFIX'],add_special_tokens=False)[0]
        if item['input_ids'][item['prefix_length']:item['prefix_length']+len(target)].tolist()!=target:
            raise ValueError('Category token boundary differs from the decoder.')
        terms=[]
        for j,token in enumerate(target):
            allowed=allowed_category_tokens(target[:j],options,tok.bos_token_id,eos)
            if len(allowed)>1:
                logits=output.logits[0,item['prefix_length']+j-1,allowed].float()
                terms.append(-torch.log_softmax(logits,dim=0)[allowed.index(token)])
        if not terms:raise ValueError('No discriminative category tokens.')
        return torch.stack(terms).mean()


def train(design,model,tok):
    import torch
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    from pilot_8b_v8 import LORA_TARGETS
    meta=c.metadata(model);menu=category_menu();examples=data_for_training(design)
    language=engine.language_only(model,target_modules=LORA_TARGETS)
    state=set_peft_model_state_dict(language,load_file(str(Path(design['adapter'])/'adapter_model.safetensors')))
    if state.unexpected_keys or any('lora_' in k for k in state.missing_keys):raise ValueError('Incomplete V6 initialization.')
    language.train();torch.manual_seed(design['seed'])
    params=[p for name,p in language.named_parameters() if p.requires_grad]
    if any('lora_' not in n for n,p in language.named_parameters() if p.requires_grad):
        raise ValueError('Only the adapter can be updated.')
    name,param=next((n,p) for n,p in language.named_parameters() if 'lora_B' in n and p.requires_grad)
    before=param.detach().cpu().clone()
    opt=torch.optim.AdamW(params,lr=design['learning_rate'],weight_decay=.01)
    scaler=torch.cuda.amp.GradScaler(init_scale=16,growth_interval=1000)
    checkpoint=c.STORE/'pilot_resume.pt';start=0;epochs=[]
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['signature']!=c.signature():raise ValueError('Resume design mismatch.')
        loaded=set_peft_model_state_dict(language,state['adapter'])
        if loaded.unexpected_keys or any('lora_' in k for k in loaded.missing_keys):raise ValueError('Incomplete resume state.')
        opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler']);torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng']);epochs=state['epochs'];start=len(epochs);del state
    ids=[case['video_id'] for case in design['cases']]
    tick=time.monotonic();peak=0
    for epoch in range(start,design['pilot_epochs']):
        stats={t:[] for t in c.TASKS}
        for step,pair in enumerate(epoch_schedule(design['seed'],epoch,ids),1):
            engine.progress('Training six reviewed videos',epoch=epoch+1,epochs=design['pilot_epochs'],step=step,steps_per_epoch=15)
            for attempt in range(8):
                opt.zero_grad(set_to_none=True);losses=[]
                for vid,t in pair:
                    q,k,answer,h,v=examples[vid,t]
                    loss=supervised_loss(language,meta,tok,q,k,answer,h,v,menu)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss.')
                    losses.append((t,float(loss.detach())));scaler.scale(loss/2).backward()
                    del loss
                scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,1.)
                scaler.step(opt);scaler.update()
                if torch.isfinite(norm):break
            else:raise ValueError('No finite adapter gradients.')
            for t,value in losses:stats[t].append(value)
        epochs.append(dict(epoch=epoch+1,mean_loss={t:sum(v)/len(v) for t,v in stats.items()},examples=30,
                           final_gradient_norm=float(norm)))
        temporary=checkpoint.with_suffix('.partial')
        torch.save(dict(signature=c.signature(),adapter={k:v.cpu() for k,v in get_peft_model_state_dict(language).items()},
                        optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),epochs=epochs),temporary)
        temporary.replace(checkpoint);save_json(c.OUT/'epochs.json',epochs)
        peak=max(peak,round(torch.cuda.max_memory_allocated()/2**20))
    delta=float((param.detach().cpu()-before).abs().sum())
    if delta<=0:raise ValueError('Adapter did not change.')
    dest=c.STORE/'adapter'
    engine.save_adapter(language,dest)
    return dict(epochs=epochs,updates=15*len(epochs),examples_seen=30*len(epochs),adapter=str(dest),
                adapter_sha256=c.digest(dest/'adapter_model.safetensors'),trainable_parameters=sum(p.numel() for p in params),
                probed_tensor=name,weight_change_l1=delta,peak_training_mib=peak,seconds_this_invocation=round(time.monotonic()-tick))


def evaluate(design,model,tok):
    import torch
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    meta=c.metadata(model);menu=category_menu()
    language=c.language_eval(model,design['adapter']);language.eval()
    cases={r['video_id']:r for r in design['cases']}
    trained=c.read(c.OUT/'train.json')
    if c.digest(Path(trained['adapter'])/'adapter_model.safetensors')!=trained['adapter_sha256']:
        raise ValueError('Candidate checksum changed.')
    def reply(case,q,kind='chat',history=()):
        return c.cached_generate(language,meta,tok,q,c.load_visual(case,q,kind),menu,kind,history)
    runs={}
    for variant in ('v6','candidate'):
        if variant=='candidate':
            state=set_peft_model_state_dict(language,load_file(str(Path(trained['adapter'])/'adapter_model.safetensors')))
            if state.unexpected_keys or any('lora_' in k for k in state.missing_keys):raise ValueError('Incomplete candidate state.')
        path=c.OUT/(variant+'_raw.json')
        # Full raw outputs, including exact generated history, survive a later retry.
        run=c.read(path) if path.exists() else dict(cases={},swaps={},design=c.signature(),
                       adapter_sha256=design['adapter_sha256'] if variant=='v6' else trained['adapter_sha256'])
        expected_sha=design['adapter_sha256'] if variant=='v6' else trained['adapter_sha256']
        if run['design']!=c.signature() or run['adapter_sha256']!=expected_sha:raise ValueError('Stale evaluation record.')
        for vid,case in cases.items():
            if vid in run['cases']:continue
            engine.progress('Evaluating genuine four-turn conversations',variant=variant,video_id=vid)
            item=dict(category=reply(case,c.CATEGORY,'id'),turns=[])
            history=[]
            for q in case['questions']:
                pred=reply(case,q,history=history);item['turns'].append(pred)
                history.extend([dict(role='user',content=q),dict(role='assistant',content=pred['text'])])
            # Same neutral question for all six clips, without reference history or leading wording.
            item['direct_type']=reply(case,c.CATEGORY)
            run['cases'][vid]=item;save_json(path,run)
        for pair in design['swap_pairs']:
            for host,donor in (pair,pair[::-1]):
                if host in run['swaps']:continue
                engine.progress('Testing fixed-history visual swap',variant=variant,original=host,donor=donor)
                observed=run['cases'][host]
                history=observed['turns'][2]['history']
                # No source name or ID goes into the model. Only the source pixels change.
                swapped=reply(cases[donor],c.CATEGORY,history=history)
                id_swapped=reply(cases[donor],c.CATEGORY,'id')
                if swapped['prompt_sha']!=observed['turns'][2]['prompt_sha'] or id_swapped['prompt_sha']!=observed['category']['prompt_sha']:
                    raise ValueError('Swap changed text inputs.')
                run['swaps'][host]=dict(donor=donor,category=id_swapped,followup=swapped,original_turn_index=2)
                save_json(path,run)
        runs[variant]=run
    refs={r['video_id']:r['provided_category'] for r in c.rows(c.REVIEW)}
    metrics={}
    for variant,run in runs.items():
        cats={v:r['category']['text'] for v,r in run['cases'].items()}
        metrics[variant]=dict(category_correct=sum(x==refs[v] for v,x in cats.items()),
            normal_category_false_positives=sum(int(cats[v][-2:])<18 for v in c.IDS[:3]),
            swapped_category_matches_donor=sum(s['category']['text']==refs[s['donor']] for s in run['swaps'].values()),
            category_by_video=cats)
    return dict(metrics=metrics,training_fit_only=True,deployment_selected=False)


if __name__=='__main__':
    stage=sys.argv[1];design=c.preflight()
    if not c.read(c.OUT/'replay.json')['passed']:raise ValueError('Parity failed.')
    model,tok=c.setup()
    result=(train if stage=='train' else evaluate)(design,model,tok)
    import torch
    result.update(completed=True,design=c.signature(),peak_gpu_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    save_json(c.OUT/(stage+'.json'),result)
