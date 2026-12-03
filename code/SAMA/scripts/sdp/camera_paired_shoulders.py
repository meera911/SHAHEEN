"""Fine-tune from the history repair on camera-matched examples and test frozen views."""
import argparse
from pathlib import Path

from audit_shoulder_camera_pairs import OUT, RESERVE
import shoulder_multiturn_pilot as first
from shoulder_multiturn_pilot import TYPE, SCENE, ACTOR, pair, p, transfer, repair
from reviewed_pilot_train import data_for_training
from test_sama_videos import save_json

STORE=first.STORE.parent/'SAMA_8B_CAMERA_PAIRED_SHOULDERS_V2'
# Every row covers one contiguous source interval, inclusive of the last frame.
PAIRS=[
    ('train','white-edge-truck-road',
     ('5.6',34,85,'A light SUV passes vehicles on the paved strip beyond the solid white line.',
      'The light SUV to the left of the cars in the traffic lane.','The SUV overtakes traffic on the hard shoulder.'),
     ('19.1',8,59,'Cars travel inside the solid white line while trucks continue in the next lane.',
      'The grey car behind the light car and the trucks beside them.','No traffic violation is apparent in this interval.')),
    ('train','yellow-edge-pickup-road',
     ('5.8',269,290,'A dark pickup passes alongside a white SUV with its wheels outside the yellow edge line.',
      'The dark pickup on the paved strip to the left of the white SUV.','Overtaking from the hard shoulder.'),
     ('5.8',0,21,'A light SUV and a sedan travel along marked lanes. The paved strip left of the yellow line is clear.',
      'The light SUV near the yellow line and the sedan in the adjacent lane.','No violation is apparent. The vehicles are in their travel lanes.')),
    ('train','tree-and-gantry-road',
     ('5.9',0,30,'A light vehicle travels beyond the left yellow line and moves ahead of traffic.',
      'The light vehicle between the yellow line and the barrier.','The vehicle uses the hard shoulder to pass traffic.'),
     ('5.9',184,214,'Traffic passes under the gantry with the vehicles to the right of the yellow line.',
      'The vehicles in the left travel lane. The shoulder beside them is clear.','No traffic violation is visible.')),
    ('reserved','white-edge-overhead-shadow',('5.1',63,93),('5.1',0,30)),
    ('reserved','right-edge-grass-verge',('5.5',86,105),('5.5',0,19)),
]


def design():
    rows={r['video_id']:r for r in p.rows(transfer.TEMPORAL/'all_annotations.jsonl') if r['video_available']}
    parent=p.read(repair.OUT/'train.json');audit=p.read(OUT/'camera_audit.json')
    if p.digest(Path(parent['adapter'])/'adapter_model.safetensors')!=transfer.REPAIR_SHA:raise ValueError('Parent drift')
    if set(audit['reserve'])!=set(RESERVE) or any(c['flag'] for c in audit['comparisons']):raise ValueError('Review camera matches before running')
    if audit['known_same_camera']['cells']<5 or audit['known_same_camera']['inliers']<15:raise ValueError('Camera screen missed the known common view')
    cases={};paired={'train':[],'reserved':[]}
    def case(vid,lo,hi):
        row=rows[vid];sha=row['source_video_sha256']
        if not (0<=lo<=hi<row['frame_count']) or p.digest(Path(row['video']))!=sha:raise ValueError('Bad interval '+vid)
        return dict(video_id=vid,source=row['video'],sha=sha,first=lo,frames=hi-lo+1,last=hi,
                    source_category=row['class_id'],fps=row['fps'],whole_source_frames=row['frame_count'])
    for split,cam,pos,neg in PAIRS:
        ids=[]
        for event,rec in [(True,pos),(False,neg)]:
            vid,a,b,*targets=rec;key=f'{vid}_f{a}_{b}';c=case(vid,a,b)
            c.update(key=key,cam=cam,event=event,targets=targets)
            if audit['sources'][vid]!=c['sha']:raise ValueError('Camera source mismatch')
            if (split=='train' and len(targets)!=3) or (split=='reserved' and targets):raise ValueError('Bad training/evaluation targets')
            cases[key]=c;ids.append(key)
        if cases[ids[0]]['frames']!=cases[ids[1]]['frames']:raise ValueError('Pair lengths differ')
        if pos[0]==neg[0] and max(pos[1],neg[1])<=min(pos[2],neg[2]):raise ValueError('Overlap within pair')
        paired[split].append(ids)
    residential=case('19.2',0,rows['19.2']['frame_count']-1)
    reviewed=next(r for r in p.rows(p.REVIEW) if r['video_id']=='19.2')
    residential.update(key='19.2_full',event=False,targets=[reviewed[k] for k in ('scene_answer_reviewed','actor_answer_reviewed','type_answer_reviewed')])
    if not all(residential['targets']):raise ValueError('Missing residential replay')
    held={cases[k]['sha'] for grp in paired['reserved'] for k in grp}
    exposed={audit['sources'][v] for v in audit['train_and_ancestors']}
    if held & exposed:raise ValueError('Holdout used for training')
    prior=p.read(first.OUT/'design.json')
    if prior['parent_sha']!=transfer.REPAIR_SHA:raise ValueError('Historical regression baseline drift')
    return dict(cases=cases,pairs=paired,residential=residential,regression=prior['regression'],
                parent=parent['adapter'],parent_sha=transfer.REPAIR_SHA,epochs=1,learning_rate=.000020,seed=49201,
                camera_audit=p.digest(OUT/'camera_audit.json'),previous_baseline=p.digest(first.OUT/'parent_raw.json'),
                rehearsal=p.signature(),parent_six_outputs=p.digest(first.HIST),historical_review=p.digest(first.OUT/'grades.json'),
                selection='One pass at fixed learning rate, final checkpoint only. Equal-length opposing examples per view. Preserve general traffic answers with highway, residential, crossing, turning and unsafe-entry replay. Parents and candidates both generate their own preceding turns.',
                gate='Require better direct shoulder recall on reserved pairs, no loss of shoulder recall after dialogue, and no increase in direct or dialogue false accusations there or on the eleven-clip regression. Report exact numbered IDs separately on supplied whole-video labels. A pass supports additional research only.')


def validate():
    d=p.read(OUT/'design.json')
    if d!=design():raise ValueError('Frozen inputs differ')
    return d


def encode(model,c):
    return first.encode(model,c,out=OUT,store=STORE)


def training_keys(d):
    return [k for group in d['pairs']['train'] for k in group]+[d['residential']['key']]


def warmup(d,model,tok):
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    cases=dict(d['cases']);cases[d['residential']['key']]=d['residential']
    bank={}
    for k in training_keys(d):
        engine.progress('Encoding paired training footage',video=k);bank[k]=encode(model,cases[k])
    meta=p.metadata(model);lang=p.language_eval(model,d['parent']);menu=category_menu()
    hist={}
    for k in bank:
        h=[]
        for q in (SCENE,ACTOR):
            a=p.cached_generate(lang,meta,tok,q,bank[k]['chat',q],menu,'chat',h)
            h+=pair(q,a['text'])
        hist[k]=h
    save_json(OUT/'training_histories.json',hist)
    return dict(training_views=len(bank))


def train(d,model,tok):
    import torch
    history={k:c['turns'][2]['history'] for k,c in p.read(first.HIST)['cases'].items()}
    history.update(p.read(OUT/'training_histories.json'))
    cases=dict(d['cases']);res=d['residential']['key'];cases[res]=d['residential']
    bank={};sig=p.digest(OUT/'design.json')
    for k in training_keys(d):
        data=torch.load(STORE/'features'/(k+'.pt'),map_location='cpu',weights_only=True)
        if data['design']!=sig or data['source']!=cases[k]['sha']:raise ValueError('Stale training features')
        bank[k]=data['visuals']
    old=data_for_training(p.preflight())
    def item(k,task,h):
        q={'id':TYPE,'type':TYPE,'scene':SCENE,'actor':ACTOR}[task]
        if k in bank:
            kind='id' if task=='id' else 'chat'
            if kind=='id' and k!=res:raise ValueError('Only a complete catalog-labelled source gets ID supervision')
            ans=cases[k]['source_category'] if kind=='id' else cases[k]['targets'][{'scene':0,'actor':1,'type':2}[task]]
            return q,kind,ans,h,bank[k][kind,q]
        oq,kind,ans,_,vis=old[k,task]
        if oq!=q:raise ValueError('Incompatible replay prompt')
        return q,kind,ans,h,vis
    groups=[]
    for pos,neg in d['pairs']['train']:
        for task in ['scene','actor','type']:
            groups.append([item(k,task,history[k][:2] if task=='actor' else []) for k in (pos,neg)])
        # Identical parent-generated text on opposing footage requires the next answer to follow the current image.
        for shared in [history[pos],history[neg]]:
            groups.append([item(k,'type',shared) for k in (pos,neg)])
    for event,normal in [('3.2',res),('5.2','18.4'),('12.1','18.5'),('3.2','20.1')]:
        for task in ('type','id'):
            groups.append([item(k,task,[]) for k in (event,normal)])
        groups.append([item(k,'type',history[k]) for k in (event,normal)])
    for task in ('scene','actor'):
        groups.append([item(k,task,history[k][:2] if task=='actor' else []) for k in ('3.2',res)])
    groups.append([item(k,'type',history['3.2']) for k in ('3.2',res)])
    groups.append([item(k,'type',history[res]) for k in ('3.2',res)])
    return first.fit_groups(d,model,tok,groups,out=OUT,store=STORE)


def evaluate(d,model,tok):
    from safetensors.torch import load_file
    from finetune_8b_v2_pilot import category_menu
    import finetune_sama_8b as engine
    candidates=[d['cases'][k] for group in d['pairs']['reserved'] for k in group]
    meta=p.metadata(model);menu=category_menu()
    # Cache only the new intervals. The previous whole-video visual cache used the identical runtime recipe.
    for c in candidates:encode(model,c)
    for c in d['regression']:
        if not first.feature_file(c).is_file():raise ValueError('Historical comparison cache missing')
    lang=p.language_eval(model,d['parent']);trained=p.read(OUT/'train.json')
    previous=p.read(first.OUT/'parent_raw.json')['cases'];sig=p.digest(OUT/'design.json')
    for name,sha in [('parent',d['parent_sha']),('candidate',trained['adapter_sha'])]:
        if name=='candidate':
            weights=Path(trained['adapter'])/'adapter_model.safetensors'
            if p.digest(weights)!=sha:raise ValueError('Weights changed')
            repair.load_weights(lang,load_file(str(weights)))
        path=OUT/(name+'_raw.json');raw=p.read(path) if path.exists() else dict(design=sig,adapter=sha,cases={},swaps={})
        if raw['adapter']!=sha or raw['design']!=sig:raise ValueError('Incorrect generation archive')
        def generate(q,vis,h=(),kind='chat'):return p.cached_generate(lang,meta,tok,q,vis[kind,q],menu,kind,h)
        for c in candidates+d['regression']:
            k=c['key']
            if k in raw['cases']:continue
            engine.progress('Testing camera-paired adapter',model=name,clip=k)
            if k in previous and name=='parent':
                raw['cases'][k]=previous[k]
            else:
                vis=encode(model,c) if 'cam' in c else first.encode(model,c)
                ans=dict(direct=generate(TYPE,vis),category=generate(TYPE,vis,kind='id'),turns=[]);h=[]
                for q in (SCENE,ACTOR,TYPE):
                    a=generate(q,vis,h);h+=pair(q,a['text']);ans['turns'].append(a)
                raw['cases'][k]=ans
            save_json(path,raw)
        for pos,neg in d['pairs']['reserved']:
            for target,donor in [(pos,neg),(neg,pos)]:
                if target in raw['swaps']:continue
                # Freeze parent wording for both models, independently of their own-dialogue evaluation.
                frozen=p.read(OUT/'parent_raw.json')['cases'][donor]['turns'][2]
                ans=generate(TYPE,encode(model,d['cases'][target]),frozen['history'])
                if ans['prompt_sha']!=frozen['prompt_sha']:raise ValueError('The swapped prompt changed')
                raw['swaps'][target]=dict(donor=donor,reply=ans);save_json(path,raw)
    return dict(reserved_windows=len(candidates),reserved_views=len(d['pairs']['reserved']),regression=len(d['regression']))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','run','warmup','train','evaluate'])
    stage=ap.parse_args().stage
    if stage=='prepare':
        OUT.mkdir(exist_ok=True);(STORE/'features').mkdir(parents=True,exist_ok=True)
        if (OUT/'design.json').exists():validate()
        else:save_json(OUT/'design.json',design())
    elif stage=='run':first.controller(validate(),out=OUT,worker=__file__,name='Camera-paired shoulder comparison')
    else:
        d=validate();model,tok=p.setup()
        import torch
        import finetune_sama_8b as engine
        engine.ROOT=OUT
        result={'warmup':warmup,'train':train,'evaluate':evaluate}[stage](d,model,tok)
        result.update(completed=True,design=p.digest(OUT/'design.json'),peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
        save_json(OUT/(stage+'.json'),result)
