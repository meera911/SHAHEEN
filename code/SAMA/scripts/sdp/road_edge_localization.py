"""Compare frozen SAMA adapters on unmarked video and actor-marked road-edge stills."""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import camera_paired_shoulders as camera
from shoulder_multiturn_pilot import p, transfer, repair
from test_sama_videos import save_json

OUT = camera.OUT.parent / 'road_edge_localization_8b_v1'
QUESTIONS = {
    'pass': 'Does a vehicle pass traffic while partly or fully beyond a solid road-edge line? Answer yes, no, or unclear, then briefly describe what you see.',
    'middle': "Where is the middle of the marked vehicle's lower rear relative to the solid road-edge line? Answer image-left, image-right, centered on the line, or unclear.",
    'incursion': 'At road level, does part of the marked vehicle extend across the solid road-edge line onto the shoulder, or is it inside the travel lane? Answer extends onto the shoulder, inside the travel lane, or unclear.',
    'shoulder': 'As seen in the image, which side of the solid edge line next to the marked vehicle is the paved shoulder? Answer image-left, image-right, or unclear.',
}
STILL = ('marked', 'zoom', 'mirror')
MOVING = ('video', 'camera_crop')
ANCHORS = {'5.1_f63_93': 78, '5.1_f0_30': 25, '5.5_f86_105': 95, '5.5_f0_19': 9}
CAMERAS = {'5.1': ('left', [0,0,1080,1080], [602,619,932,883]),
           '5.5': ('right', [700,0,1780,1080], [1065,393,1381,696])}
CANDIDATE_SHA = '9a23c5dfb8cff04620893dc4a8766217418cbbe73dae1b8f4ec78532bfc6e6b6'


def reference(xml, frame):
    polygon = xml.find(f".//track[@label='hardshoulder']/polygon[@frame='{frame}']")
    points = [tuple(map(float, pair.split(','))) for pair in polygon.get('points').split(';')]
    box = xml.find(f".//track[@label='vehicle']/box[@frame='{frame}']")
    box = None if box is None or box.get('outside') == '1' else [float(box.get(k)) for k in ('xtl','ytl','xbr','ybr')]
    return points, box


def stripe(points, y):
    xs = [x + (a-x)*(y-b)/(c-b) for (x,b),(a,c) in zip(points, points[1:]+points[:1]) if min(b,c) <= y < max(b,c)]
    if len(xs) != 2:
        raise ValueError(f'Expected one stripe at y={y}: {xs}')
    return sorted(xs)


def measure(points, y, x1, x2, side):
    lo, hi = stripe(points, y)
    center = (x1+x2)/2
    outside = lo-x1 if side == 'left' else x2-hi
    fraction = float(np.clip(outside/(x2-x1), 0, 1))
    return dict(middle='left' if center < lo else 'right' if center > hi else 'center',
                incursion='extends' if fraction >= .15 else 'inside', fraction=round(fraction,4),
                offset_px=round(float(center-(lo+hi)/2),1), row=round(float(y),1))


def geometry(case, ordinary):
    xml = ET.parse(case['xml'])
    anchor = case['anchor']
    frames = range(case['first'], case['last']+1) if case['event'] else [anchor]
    rows = {}
    for frame in frames:
        path = Path(case['masks']) / f'frame_{frame:06d}.png'
        points, box = reference(xml, frame)
        mask = np.asarray(Image.open(path).convert('L')) > 0
        if mask.shape != (1080,1920) or bool(box) != case['event'] or bool(mask.any()) != case['event']:
            raise ValueError(f'Unexpected source or mask coverage at {frame}')
        target = box or ordinary
        row = dict(mask_sha=p.digest(path), box=target, probes={})
        if mask.any():
            ys = np.flatnonzero(mask.any(axis=1))
        for fraction in (.87,.91,.95):
            y = target[1] + fraction*(target[3]-target[1])
            values = {'box':measure(points,y,target[0],target[2],case['side'])}
            if mask.any():
                y = round(ys[0]+fraction*(ys[-1]-ys[0]))
                xs = np.flatnonzero(mask[y])
                values['mask'] = measure(points,y,xs[0],xs[-1],case['side'])
            row['probes'][str(fraction)] = values
        rows[str(frame)] = row
    return rows


def build_design():
    prior = p.read(camera.OUT/'design.json')
    trained = p.read(camera.OUT/'train.json')
    adapters = {'parent':dict(folder=prior['parent'],sha=transfer.REPAIR_SHA),
                'candidate':dict(folder=trained['adapter'],sha=CANDIDATE_SHA)}
    for adapter in adapters.values():
        if p.digest(Path(adapter['folder'])/'adapter_model.safetensors') != adapter['sha']:
            raise ValueError('Frozen adapter changed')
    cases = {}
    keys = [k for pair in prior['pairs']['reserved'] for k in pair]
    if set(keys) != set(ANCHORS):
        raise ValueError('Reserved sample changed')
    for key in keys:
        case = dict(prior['cases'][key])
        source = Path(case['source'])
        if p.digest(source) != case['sha']:
            raise ValueError('Video changed')
        side, crop, ordinary = CAMERAS[case['video_id']]
        xml = p.SDP/'SDP-videos-boxing'/(source.stem+'.xml')
        case.update(anchor=ANCHORS[key], side=side, crop=crop, xml=str(xml), xml_sha=p.digest(xml),
                    masks=str(OUT.parent/'full_masks_8b'/source.stem/'track_1'))
        rows = geometry(case, ordinary)
        ref = rows[str(case['anchor'])]
        expected = ref['probes']['0.91']['box']
        case.update(geometry=rows, target_box=ref['box'], expected=dict(middle=expected['middle'],incursion=expected['incursion'],
                    shoulder=side, **{'pass':'yes' if case['event'] else 'no'}))
        cases[key] = case
    return dict(adapters=adapters, cases=cases, questions=QUESTIONS, moving=list(MOVING), still=list(STILL),
                previous_design=p.digest(camera.OUT/'design.json'),
                rules='Source boxes mark the event vehicle. Ordinary anchor targets were selected by visual inspection. Use the midpoint of the lower rear at 91% of height, with the painted stripe as the centered band. Shoulder extension requires at least 15% of width beyond the outer paint edge. Inspect 87% and 95% as sensitivity checks. Each static input repeats one image five times. Mirroring reverses left and right only. All questions have empty history.')


def marked_views(image, box):
    view = image.copy()
    draw = ImageDraw.Draw(view)
    x1,y1,x2,y2 = map(round,box)
    for x, dx in ((x1-6,1),(x2+6,-1)):
        for y, dy in ((y1-6,1),(y2+6,-1)):
            draw.line([(x+dx*25,y),(x,y),(x,y+dy*25)], fill='#00ffff',width=5)
    size = min(1080, max(600,3*max(x2-x1,y2-y1)))
    left = max(0,min(image.width-size,(x1+x2-size)//2))
    top = max(0,min(image.height-size,(y1+y2-size)//2))
    zoom = view.crop((left,top,left+size,top+size))
    return dict(marked=view, zoom=zoom, mirror=ImageOps.mirror(zoom))


def evaluate(d):
    import torch
    from finetune_8b_v2_pilot import category_menu
    import finetune_sama_8b as engine
    from safetensors.torch import load_file
    from run_sama import read_frames
    model, tok = p.setup()
    engine.ROOT = OUT
    bank = {}
    for key,c in d['cases'].items():
        engine.progress('Encoding road-edge evidence', video=key)
        indices = [c['first']+i for i in p.split_indices(c['frames'])]
        frames = read_frames(c['source'],indices)
        still = read_frames(c['source'],[c['anchor']])[0]
        for arm in MOVING+STILL:
            if arm in MOVING:
                inputs = frames if arm == 'video' else [im.crop(c['crop']) for im in frames]
                tasks = ['pass']
            else:
                inputs = [marked_views(still,c['target_box'])[arm]]*5
                tasks = ['middle','incursion','shoulder']
            vs = transfer.features(model,c,images=inputs,chat_questions=[QUESTIONS[t] for t in tasks],include_id=False)
            bank[key,arm] = {t:vs['chat',QUESTIONS[t]] for t in tasks}
    menu,meta = category_menu(),p.metadata(model)
    language = p.language_eval(model,d['adapters']['parent']['folder'])
    torch.cuda.empty_cache()
    sig = p.digest(OUT/'design.json')
    for variant, adapter in d['adapters'].items():
        if variant != 'parent':
            repair.load_weights(language,load_file(str(Path(adapter['folder'])/'adapter_model.safetensors')))
        path = OUT/(variant+'_raw.json')
        raw = p.read(path) if path.exists() else dict(design=sig,adapter=adapter['sha'],cases={})
        if raw['design'] != sig or raw['adapter'] != adapter['sha']:
            raise ValueError('Cached predictions belong to another run')
        for (key,arm),visuals in bank.items():
            answers = raw['cases'].setdefault(key,{})
            if arm in answers:
                continue
            engine.progress('Generating road-edge answers', adapter=variant,video=key,view=arm)
            answers[arm] = {t:p.cached_generate(language,meta,tok,QUESTIONS[t],v,menu,'chat') for t,v in visuals.items()}
            save_json(path,raw)
    save_json(OUT/'evaluate.json',dict(completed=True, design=sig, peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['prepare','run','evaluate'])
    stage = ap.parse_args().stage
    d = build_design()
    path = OUT/'design.json'
    if stage == 'prepare' and not path.exists():
        OUT.mkdir(exist_ok=True)
        save_json(path,d)
    if d != p.read(path):
        raise ValueError('Prepared diagnostic changed')
    if stage == 'run':
        camera.first.controller(d,out=OUT,worker=__file__,name='Road-edge localization',stages=('evaluate',))
    elif stage == 'evaluate':
        evaluate(d)


if __name__ == '__main__':
    main()
