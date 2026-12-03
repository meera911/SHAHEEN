"""Compare cached SAMA whole-frame moments with motion-selected patch features on frozen splits."""
import collections
import hashlib
import json
import math
from pathlib import Path

from test_sama_videos import save_json


SDP = Path(__file__).resolve().parents[3]
SPLITS = SDP/'SDP-sama'/'temporal_groundtruth_v1'
STORE = Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN/features')
OUT = SDP/'SDP-sama'/'moving_patch_probe_8b'
QUESTION = 'Which traffic violation, if any, occurs?'


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare():
    from finetune_sama_8b import RECIPE
    rows = {}
    for split in ('train', 'validation', 'development'):
        rows[split] = [json.loads(line) for line in (SPLITS/(split+'.jsonl')).read_text().splitlines()]
    all_rows = sum(rows.values(), [])
    if [len(v) for v in rows.values()] != [122,15,20]:
        raise ValueError('Frozen split sizes changed')
    if len({r['video_id'] for r in all_rows})!=len(all_rows) or len({r['source_video_sha256'] for r in all_rows})!=len(all_rows):
        raise ValueError('Duplicate source identity or hash across splits')
    return dict(method='At each of four consecutive dense-frame pairs select 64 of 256 patches by largest cosine dissimilarity. Pool signed and absolute channel changes and foreground appearance. Average its linear kernel with the whole-frame-moment kernel at equal weight. Fit one class-balanced ridge (alpha 1) to each arm.',
                cache_recipe=RECIPE, splits={key:file_hash(SPLITS/(key+'.jsonl')) for key in rows},
                implementation=file_hash(Path(__file__)), comparison='All thresholds fixed before scoring; holdout labels used only to score. No test-set access. Some cameras may recur across independent source files.'), rows


def descriptors(visual):
    import torch
    import torch.nn.functional as F
    if visual.shape != (1312,4096) or not torch.isfinite(visual).all():
        raise ValueError('Invalid visual features')
    dense = visual[:1280].float().reshape(5,256,4096)
    temporal = visual[1280:].float()
    global_features = torch.cat([dense.mean((0,1)),dense.mean(1).std(0),temporal.mean(0),temporal.std(0)])
    delta = dense[1:]-dense[:-1]
    change = 1-F.cosine_similarity(dense[1:],dense[:-1],dim=2)
    selected = change.topk(64,dim=1).indices
    times = torch.arange(4)[:,None]
    motion = torch.cat([dense[1:][times,selected].mean((0,1)),delta[times,selected].mean((0,1)),
                        delta[times,selected].abs().mean((0,1))])
    return global_features,motion


def measured(expected,predicted):
    counts=collections.Counter(expected)
    successes=collections.Counter(e for e,p in zip(expected,predicted) if e==p)
    ordinary=[p for e,p in zip(expected,predicted) if e>=18]
    return dict(clips=len(expected),correct=sum(successes.values()),categories_present=len(counts),
                macro_recall=sum(successes[e]/total for e,total in counts.items())/len(counts),
                ordinary=len(ordinary),false_alerts=sum(p<18 for p in ordinary))


def run():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    plan,rows=prepare()
    OUT.mkdir(exist_ok=True)
    path=OUT/'design.json'
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError('Frozen comparison changed')
    if not path.exists():save_json(path,plan)
    all_rows=sum(rows.values(),[])
    features=[[],[]]
    for r in all_rows:
        cache=STORE/('sama_'+r['video_id'].replace('.','_')+'.turn2.pt')
        item=torch.load(cache,map_location='cpu',weights_only=True)
        if item['question']!=QUESTION or item['recipe']!=plan['cache_recipe'] or item['source_sha256']!=r['source_video_sha256']:
            raise ValueError('Invalid cache '+r['video_id'])
        for block,datum in zip(features,descriptors(item['visual'])):block.append(datum)
    n=len(rows['train'])
    kernels=[]
    for block in features:
        array=torch.stack(block)
        train=array[:n]
        values=F.normalize((array-train.mean(0))/train.std(0,unbiased=False).clamp_min(.01),dim=1)
        kernels.append(values@values[:n].T)
    train_labels=torch.tensor([int(r['class_id'][-2:])-1 for r in rows['train']])
    counts=torch.bincount(train_labels,minlength=20)
    if not torch.all(counts>0):raise ValueError('Missing training category')
    weights=n/(20*counts[train_labels].float())
    targets=F.one_hot(train_labels,20).float()
    predictions={}
    for name,kernel in [('whole',kernels[0]),('motion_and_whole',(kernels[0]+kernels[1])/2)]:
        dual=torch.linalg.solve(kernel[:n]+torch.diag(1/weights),targets)
        predictions[name]=(kernel[n:]@dual).argmax(1).add(1).tolist()
    held=all_rows[n:]
    pred=[dict(video=r['video_id'],split=r['split'],reference=int(r['class_id'][-2:]),**{name:values[i] for name,values in predictions.items()}) for i,r in enumerate(held)]
    results={}
    for split in ('validation','development','combined'):
        data=[r for r in pred if split=='combined' or r['split']==split]
        expected=[r['reference'] for r in data]
        arms={name:measured(expected,[r[name] for r in data]) for name in predictions}
        gains=sum(r['whole']!=r['reference']==r['motion_and_whole'] for r in data)
        losses=sum(r['whole']==r['reference']!=r['motion_and_whole'] for r in data)
        discordant=gains+losses
        exact_p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(gains,losses)+1))/(2**discordant))
        results[split]=dict(arms=arms,pairs_gained=gains,pairs_lost=losses,mcnemar_two_sided_p=exact_p)
    ref=json.loads((SDP/'SDP-sama/temporal_probe_8b/results.json').read_text())['results']['moments / balanced ridge alpha 1']['predictions']
    by_id={r['video_id'].replace(' ',''):r['predicted'] for r in ref}
    if any('SDP-%02d'%r['whole']!=by_id[r['video']] for r in pred if r['split']=='validation'):
        raise ValueError('Previous whole-moment predictions did not reproduce')
    output=dict(completed=True,design_sha256=file_hash(path),validation_baseline_reproduced=True,
                device='CPU',threads=1,counts={k:len(v) for k,v in rows.items()},results=results,predictions=pred)
    save_json(OUT/'results.json',output)
    print(json.dumps(results))


if __name__=='__main__':run()
