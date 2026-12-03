#!/usr/bin/env python3
"""Run SAMA accident descriptions on sampled SDP frames and optional SAM3 tracks."""
import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SDP = Path(__file__).resolve().parents[3]


def load_model(path, quantized=False):
    import torch
    from transformers import AutoModel
    options = dict(torch_dtype=torch.float16, low_cpu_mem_usage=True,
                   use_flash_attn=False, trust_remote_code=True, local_files_only=True)
    if quantized:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, BitsAndBytesConfig
        config = AutoConfig.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
        with init_empty_weights():
            skeleton = AutoModel.from_config(config, trust_remote_code=True, use_flash_attn=False)
        if not hasattr(skeleton, 'language_model'):
            raise RuntimeError('Expected a separate language_model for selective quantization')
        skip = [name for name, _ in skeleton.named_children() if name != 'language_model']
        skip.append('language_model.lm_head')
        del skeleton
        options.update(device_map={'': 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=skip))
    model = AutoModel.from_pretrained(str(path), **options).eval()
    if quantized:
        import bitsandbytes as bnb
        converted = [name for name, module in model.named_modules() if isinstance(module, bnb.nn.Linear4bit)]
        if not converted or any(not name.startswith('language_model.') for name in converted):
            raise RuntimeError('Selective language-model quantization was not applied correctly')
        print(json.dumps(dict(quantized_linear_modules=len(converted), fp16_modules=skip)), flush=True)
    else:
        model = model.cuda()
    return model


def clean_prediction(raw):
    value = re.sub(r'<\|[^>]+\|>|</?p>|\[SEG\]', '', raw)
    return ' '.join(value.split())


def read_frames(path, indices):
    images = []
    cap = cv2.VideoCapture(str(path))
    wanted = set(indices)
    try:
        for frame in range(max(indices) + 1):
            if not cap.grab():
                raise RuntimeError(f'Cannot decode frame {frame} of {path}')
            if frame in wanted:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise RuntimeError(f'Cannot retrieve frame {frame}')
                images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    return images


def action_crop(record, indices):
    """Find a fixed context crop from annotations, without reading caption references."""
    wanted = set(indices)
    with (Path(record['masks']) / 'manifest.csv').open(newline='') as stream:
        boxes = [tuple(float(row[k]) for k in ('xtl', 'ytl', 'xbr', 'ybr'))
                 for row in csv.DictReader(stream) if int(row['frame']) in wanted]
    if not boxes:
        return None
    width, height = record['width'], record['height']
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    aspect = width / height
    crop_width = min(width, max(width * 0.4, (x2 - x1) * 1.8, (y2 - y1) * 1.8 * aspect))
    crop_height = min(height, crop_width / aspect)
    left = round(max(0, min((x1 + x2 - crop_width) / 2, width - crop_width)))
    top = round(max(0, min((y1 + y2 - crop_height) / 2, height - crop_height)))
    return left, top, min(width, left + round(crop_width)), min(height, top + round(crop_height))


def resize_mask(mask, size):
    # Retain any foreground coverage: nearest sampling can erase small objects.
    coverage = cv2.resize((mask > 0).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return (coverage > 0).astype(np.float32)


def track_masks(record, indices, track, crop=None):
    import torch
    rows = {}
    manifest = Path(record['masks']) / 'manifest.csv'
    with manifest.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if int(row['track_id']) == track:
                rows[int(row['frame'])] = row
    small, large = [], []
    for frame in indices:
        row = rows.get(frame)
        if row is None:
            mask = np.zeros((record['height'], record['width']), np.uint8)
        else:
            mask = cv2.imread(str(Path(record['masks']) / row['mask']), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (record['height'], record['width']):
                raise RuntimeError(f'Invalid mask for frame {frame}, track {track}')
        if crop:
            left, top, right, bottom = crop
            mask = mask[top:bottom, left:right]
        small.append(resize_mask(mask, 16))
        large.append(resize_mask(mask, 112))
    if not any(np.any(mask) for mask in small):
        raise ValueError(f'Track {track} is empty at the sampled frames; increase --frames')
    return [torch.from_numpy(np.stack(small))], [torch.from_numpy(np.stack(large))]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', default='6. 6')
    p.add_argument('--track', type=int)
    p.add_argument('--all-tracks', action='store_true')
    p.add_argument('--frames', type=int, default=16)
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--repetition-penalty', type=float, default=1.1)
    p.add_argument('--no-repeat-ngram-size', type=int, default=6)
    p.add_argument('--model', type=Path, default=SDP / '.checkpoints/SAMA_1B')
    p.add_argument('--load-in-4bit', action='store_true', help='NF4 language model; keep vision and mask modules in FP16')
    p.add_argument('--output', type=Path, default=SDP / 'SDP-sama/results')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--view', choices=['full', 'action'], default='full')
    p.add_argument('--prompt-style', choices=['general', 'events'], default='general')
    p.add_argument('--vision-batch-size', type=int, default=8)
    args = p.parse_args(argv)
    if args.frames < 5:
        p.error('At least five sampled frames are required')
    if args.max_new_tokens < 1 or args.repetition_penalty < 1 or args.no_repeat_ngram_size < 0:
        p.error('Invalid generation limits')
    if args.vision_batch_size < 1:
        p.error('Vision batch size must be positive')
    return args


def prepare_plan(args, record):
    indices = sorted(set(np.linspace(0, record['frame_count'] - 1, args.frames).round().astype(int).tolist()))
    crop = action_crop(record, indices) if args.view == 'action' else None
    plan = dict(video_id=record['video_id'], video=record['video'], frame_indices=indices,
                timestamps_seconds=[round(i / record['fps'], 3) for i in indices],
                model=str(args.model), dense_frame_policy='five uniformly distributed sampled frames',
                generation=dict(max_new_tokens=args.max_new_tokens, repetition_penalty=args.repetition_penalty,
                                no_repeat_ngram_size=args.no_repeat_ngram_size),
                view=args.view, crop_bounds=crop,
                prompt_style=args.prompt_style, vision_batch_size=args.vision_batch_size,
                mask_resize='area_coverage_binary',
                quantization='nf4_language_model' if args.load_in_4bit else None,
                test_run_signature=getattr(args, 'run_signature', None),
                reference_used_as_input=False)
    return indices, crop, plan


def load_runtime(args):
    import torch
    from transformers import AutoTokenizer
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    if not (args.model / 'sdp_runtime.json').exists():
        raise RuntimeError('Run setup_sama.py first to prepare the local runtime')
    model = load_model(args.model, args.load_in_4bit)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
    model.preparing_for_generation(tokenizer, max_new_tokens=args.max_new_tokens, torch_dtype=torch.float16)
    model.gen_config.repetition_penalty = args.repetition_penalty
    model.gen_config.no_repeat_ngram_size = args.no_repeat_ngram_size
    return model, tokenizer


def run_video(args, record, model, tokenizer):
    import torch
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    indices, crop, plan = prepare_plan(args, record)
    print(json.dumps(plan), flush=True)
    images = read_frames(record['video'], indices)
    if crop:
        images = [image.crop(crop) for image in images]
    pixels = torch.stack([model.transformer(im) for im in images]).to(device='cuda', dtype=torch.float16)
    sparse = list(range(len(images)))
    dense = np.linspace(0, len(images) - 1, min(5, len(images))).round().astype(int).tolist()
    if args.prompt_style == 'events':
        scene_question = ('Describe the sequence of events on the road. Focus on changes in direction, '
            'interactions between road users, and any visible unusual event. Explain what happens '
            'before and after it. If no unusual event is clear, say so.')
        region_question = ('Describe what the region <mask> does over time and how it interacts with '
            'nearby road users or objects. Focus on its motion and any visible unusual event, '
            'including what happens before and after. State only what is visible.')
    else:
        scene_question = 'Briefly describe the visible road scene and how the vehicles move.'
        region_question = 'Please describe the region <mask> in the video in detail.'
    tasks = [(None, scene_question)]
    tracks = record['tracks'] if args.all_tracks else ([args.track] if args.track is not None else [])
    for track in tracks:
        if track not in record['tracks']:
            raise ValueError(f'Unknown track {track}')
        tasks.append((track, region_question))
    predictions, skipped_tracks = [], []
    with torch.inference_mode():
        # Compute the vision encoder once and reuse its features for the same sampled frames.
        features = torch.cat([model.extract_feature(batch)
                              for batch in pixels.split(args.vision_batch_size)], dim=0)
        for track, question in tasks:
            try:
                masks, masks112 = (None, None) if track is None else track_masks(record, indices, track, crop)
            except ValueError as exc:
                if track is not None and args.all_tracks and 'empty at the sampled frames' in str(exc):
                    skipped_tracks.append(dict(track_id=track, reason=str(exc)))
                    continue
                raise
            frame_tokens = '<img>' + '<IMG_CONTEXT>' * model.patch_token + '</img>\n'
            context = '<IMG_CONTEXT>' * len(sparse) + '\n'
            region = '<vp>' + '<IMG_CONTEXT>' * 2 + '</vp>'
            text = frame_tokens * len(dense) + context + question.replace('<mask>', region)
            prompt = model.template['INSTRUCTION'].format(input=text.strip(), round=1, bot_name=model.bot_name)
            ids = torch.tensor(tokenizer.encode(prompt), device='cuda').unsqueeze(0)
            result = model.generate(pixel_values=pixels, visual_features=features, input_ids=ids,
                attention_mask=torch.ones_like(ids, dtype=torch.bool), prompts=question,
                sparse_indices=sparse, dense_indices=dense, video_prompt_masks=masks,
                video_prompt_masks_64=masks112, mask_count=[1] if track is not None else None,
                generation_config=model.gen_config, bos_token_id=tokenizer.bos_token_id,
                stopping_criteria=model.stop_criteria, output_hidden_states=False, return_dict_in_generate=True)
            raw = tokenizer.decode(result.sequences[0], skip_special_tokens=False).strip()
            prediction = clean_prediction(raw)
            predictions.append(dict(track_id=track, question=question, prediction=prediction, raw_prediction=raw,
                generated_phrases=re.findall(r'<p>\s*(.*?)\s*</p>', raw), generated_tokens=int(result.sequences.shape[-1])))
            print(json.dumps(predictions[-1]), flush=True)
    plan.update(predictions=predictions, skipped_tracks=skipped_tracks, reference=record['reference'],
                runtime=json.loads((args.model / 'sdp_runtime.json').read_text()),
                seconds=round(time.monotonic() - started, 1), peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 1024**2),
                note='Initial sampled-frame inference. Accuracy has not been scored against the reference captions.')
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / (record['video_id'] + '.json')
    temporary = target.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(target)
    print(f'Saved {target}', flush=True)
    return plan


def main():
    args = parse_args()
    dataset = json.loads((SDP / 'SDP-sama/dataset.json').read_text())
    record = next((r for r in dataset['videos'] if r['video_id'] == args.video), None)
    if record is None:
        raise ValueError('Unknown video ID')
    if args.prepare_only:
        print(json.dumps(prepare_plan(args, record)[2]))
        return
    model, tokenizer = load_runtime(args)
    run_video(args, record, model, tokenizer)


if __name__ == '__main__':
    main()
