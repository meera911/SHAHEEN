"""Read-only: list final split IDs, verify the v2 assignment rule reproduces them, explain each video."""
import collections, csv, hashlib, json, re, sys
from pathlib import Path
SDP=Path('/home/basit/Downloads/SDP'); OUT=Path(sys.argv[1])
norm=lambda v:re.sub(r'\s+','',str(v))
key=lambda v:tuple(int(x) for x in norm(v).split('.'))
def rows(folder,split):
    p=SDP/'SDP-sama'/folder/(split+'.jsonl')
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
S4=['train','validation','development','test']
final={s:rows('temporal_groundtruth_v1',s) for s in S4}
v2={s:rows('multiturn_8b_v2',s) for s in S4}
v1={s:rows('multiturn_8b',s) for s in S4}
v0={s:rows('adaptation',s) for s in ['train','validation','development']}
# 1. final split == v2 split (same IDs per split)
for s in S4:
    a=sorted(norm(r['video_id']) for r in final[s]); b=sorted(norm(r['video_id']) for r in v2[s])
    assert a==b,(s,'final differs from v2')
# 2. re-simulate prepare_8b_v2 assignment
allrows=[r for s in S4 for r in v1[s]]
inspected={r['source_video_sha256'] for s in ['test','development'] for r in v1[s]}
sim=collections.defaultdict(list);groups=collections.defaultdict(list)
for r in allrows:
    (sim['development'] if r['source_video_sha256'] in inspected else groups[r['class_id']]).append(r)
order={}
for c,recs in sorted(groups.items()):
    recs.sort(key=lambda r:hashlib.sha256(('shaheen-v2-fresh:'+r['source_video_sha256']).encode()).hexdigest())
    order[c]=[norm(r['video_id']) for r in recs]
    if len(recs)>=4:sim['test'].append(recs.pop(0))
    if len(recs)>=3:sim['validation'].append(recs.pop(0))
    sim['train'].extend(recs)
for s in S4:
    assert sorted(norm(r['video_id']) for r in sim[s])==sorted(norm(r['video_id']) for r in final[s]),(s,'rule does not reproduce')
print('rule reproduces final split: OK')
# 3. provenance of development videos
v0split={norm(r['video_id']):s for s in v0 for r in v0[s]}
v1split={norm(r['video_id']):s for s in v1 for r in v1[s]}
REVIEWED={'6.6','1.2','14.1'}
names={}
for s in S4:
    for r in final[s]:
        cat=r.get('catalog') or {}
        names[r['class_id']]=cat.get('name_en') or names.get(r['class_id'],'')
fresh_count={c:len(v) for c,v in order.items()}
out=[]
for s in S4:
    for r in sorted(final[s],key=lambda r:key(r['video_id'])):
        vid=norm(r['video_id']);c=r['class_id']
        if s=='development':
            why=('Development: reviewed by hand in the first SAMA-4B pilot (26 Nov), so never eligible for training' if vid in REVIEWED else
                 'Development: test video of the first multi-turn split, already used to test V1 (30 Nov), so kept out of the fresh test set')
        else:
            pos=order[c].index(vid) if vid in order[c] else None
            n=fresh_count[c]
            if s=='test':why=f'Test: first in its category hash order; {n} category videos outside development (test needs at least 4)'
            elif s=='validation':why=f'Validation: next in its category hash order; {n} category videos outside development (needs at least 3 left)'
            else:why=f'Train: remaining video of its category; {n} category videos outside development'
        out.append(dict(video_id=vid,split=s,class_id=c,category=names.get(c,''),normal_driving=c in ('SDP-18','SDP-19','SDP-20'),
            source_sha256=r['source_video_sha256'],reason=why))
with OUT.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
# 4. print lists and per-category table
for s in S4:
    ids=[o['video_id'] for o in out if o['split']==s]
    print(f'\n{s} ({len(ids)}):',', '.join(ids))
print('\nper category: class | name | train val dev test | total')
cnt=collections.Counter((o['class_id'],o['split']) for o in out)
for c in sorted(names):
    t=[cnt[(c,s)] for s in S4];print(c,'|',names[c],'|',*t,'|',sum(t))
