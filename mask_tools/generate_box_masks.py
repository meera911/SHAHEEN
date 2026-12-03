#!/usr/bin/env python3
"""Generate one SAM3 instance mask for every visible CVAT video box.

Run from any directory; defaults point to the folders beside this script:
    python generate_box_masks.py --dry-run
    python generate_box_masks.py --video "6. 6" --max-frames 3
    python generate_box_masks.py

Output: SDP-masks/<video>/track_<id>/frame_<zero-based-frame>.png
PNG values: background=0, foreground=255, at the original video resolution.
Each video's manifest.csv records its mask paths, labels, boxes and SAM scores.
Existing masks for processed frames are overwritten on subsequent runs.
Uses sam3.pt beside this script if present; --checkpoint overrides that path.
Only explicit XML boxes with outside="0" are processed, including occluded
boxes. No masks are interpolated or propagated into unannotated frames.
"""

import argparse
import csv
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Box:
    frame: int
    track_id: int
    label: str
    xyxy: tuple
    occluded: bool


@dataclass
class VideoJob:
    video: Path
    xml: Path
    width: int
    height: int
    frames: dict


def load_boxes(xml_path):
    """Read CVAT track boxes, keeping its zero-based source frame numbers."""
    root = ET.parse(xml_path).getroot()
    size = root.find("./meta/original_size")
    if size is None:
        size = root.find("./meta/task/original_size")
    if size is None:
        raise ValueError(f"{xml_path}: missing original_size")
    width, height = int(size.findtext("width")), int(size.findtext("height"))
    if width <= 0 or height <= 0:
        raise ValueError(f"{xml_path}: invalid original_size")

    frames = defaultdict(list)
    seen = set()
    for track in root.findall("track"):
        track_id = int(track.attrib["id"])
        if track_id < 0:
            raise ValueError(f"{xml_path}: negative track ID")
        for element in track.findall("box"):
            if element.get("outside", "0") == "1":
                continue
            frame = int(element.attrib["frame"])
            xyxy = tuple(float(element.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr"))
            if frame < 0 or not all(math.isfinite(v) for v in xyxy):
                raise ValueError(f"{xml_path}: invalid box at frame {frame}")
            # CVAT boxes occasionally extend slightly beyond the image edges.
            x1, y1, x2, y2 = xyxy
            xyxy = (
                max(0.0, min(x1, width)), max(0.0, min(y1, height)),
                max(0.0, min(x2, width)), max(0.0, min(y2, height)),
            )
            if xyxy[0] >= xyxy[2] or xyxy[1] >= xyxy[3]:
                raise ValueError(f"{xml_path}: empty box at frame {frame}, track {track_id}")
            if (frame, track_id) in seen:
                raise ValueError(f"{xml_path}: duplicate frame {frame}, track {track_id}")
            seen.add((frame, track_id))
            frames[frame].append(Box(
                frame, track_id, track.get("label", ""), xyxy,
                element.get("occluded", "0") == "1",
            ))
    return width, height, dict(sorted(frames.items()))


def collect_jobs(args):
    if not args.data.is_dir() or not args.boxes.is_dir():
        raise ValueError("The --data and --boxes directories must exist.")
    xml_files = sorted(args.boxes.glob("*.xml"))
    if args.video:
        name = Path(args.video).stem if args.video.endswith((".mp4", ".xml")) else args.video
        xml_files = [p for p in xml_files if p.stem == name]
    if not xml_files:
        raise ValueError("No matching XML files found.")

    jobs, missing = [], []
    for xml_path in xml_files:
        video = args.data / (xml_path.stem + ".mp4")
        if not video.is_file():
            missing.append(video.name)
            continue
        width, height, frames = load_boxes(xml_path)
        if args.max_frames is not None:
            frames = dict(list(frames.items())[:args.max_frames])
        if not frames:
            continue
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open {video}")
            actual_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                           int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if actual_size != (width, height):
                raise ValueError(f"{video.name}: video size {actual_size} differs "
                                 f"from XML size {(width, height)}")
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if count > 0 and max(frames) >= count:
                raise ValueError(f"{video.name}: box frame {max(frames)} is beyond "
                                 f"the video's {count} frames")
        finally:
            cap.release()
        jobs.append(VideoJob(video, xml_path, width, height, frames))

    if missing:
        print(f"Skipping {len(missing)} XML files without matching MP4 videos.", flush=True)
        if args.video:
            raise ValueError(f"Missing video: {missing[0]}")
    if not jobs:
        raise ValueError("No visible boxes with matching videos found.")
    return jobs


def annotated_frames(job):
    """Decode sequentially to avoid inaccurate seeks and frame misalignment."""
    cap = cv2.VideoCapture(str(job.video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {job.video}")
        last = max(job.frames)
        for frame_idx in range(last + 1):
            if not cap.grab():
                raise RuntimeError(f"{job.video.name}: cannot decode frame {frame_idx}")
            if frame_idx not in job.frames:
                continue
            ok, bgr = cap.retrieve()
            if not ok or bgr is None:
                raise RuntimeError(f"{job.video.name}: cannot retrieve frame {frame_idx}")
            if bgr.shape[:2] != (job.height, job.width):
                raise RuntimeError(f"{job.video.name}: frame {frame_idx} changed resolution")
            yield frame_idx, bgr, job.frames[frame_idx]
    finally:
        cap.release()


def process_video(job, output_root, model, processor):
    from PIL import Image

    directory = output_root / job.video.stem
    directory.mkdir(parents=True, exist_ok=True)
    generated = 0
    with (directory / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask", "video", "annotation", "frame", "track_id", "label",
                         "occluded", "xtl", "ytl", "xbr", "ybr", "sam_score",
                         "foreground_pixels"])
        for index, (frame, bgr, boxes) in enumerate(annotated_frames(job), 1):
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            state = processor.set_image(rgb)
            # Use the interactive instance API: one output per input box.
            # Coordinates are XYXY in original image pixels, not normalized.
            masks, scores, _ = model.predict_inst(
                state,
                box=np.asarray([box.xyxy for box in boxes], dtype=np.float32),
                multimask_output=False,
                return_logits=False,
                normalize_coords=True,
            )
            del state  # Release this frame's GPU features before embedding the next frame.
            # SAM3 squeezes the leading batch dimension for a single box.
            masks = np.asarray(masks).reshape(len(boxes), 1, job.height, job.width)[:, 0]
            scores = np.asarray(scores).reshape(len(boxes))
            for box, mask, score in zip(boxes, masks, scores):
                relative = Path(f"track_{box.track_id}") / f"frame_{frame:06d}.png"
                target = directory / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                binary = (mask > 0).astype(np.uint8) * 255
                if not cv2.imwrite(str(target), binary):
                    raise RuntimeError(f"Could not write {target}")
                writer.writerow([
                    relative.as_posix(), job.video.name, job.xml.name, frame,
                    box.track_id, box.label, int(box.occluded), *box.xyxy,
                    float(score), int(np.count_nonzero(binary)),
                ])
                generated += 1
            stream.flush()
            if index == 1 or index % 25 == 0 or index == len(job.frames):
                print(f"{job.video.name}: {index}/{len(job.frames)} annotated frames, "
                      f"{generated} masks", flush=True)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "SDP-Dataset")
    parser.add_argument("--boxes", type=Path, default=ROOT / "SDP-videos-boxing")
    parser.add_argument("--output", type=Path, default=ROOT / "SDP-masks")
    parser.add_argument("--sam3-dir", type=Path, default=ROOT / "sam3")
    parser.add_argument("--checkpoint", type=Path,
                        help="Local weights; defaults to sam3.pt beside this script if present, otherwise Hugging Face")
    parser.add_argument("--video", help='Process only this video stem, e.g. "6. 6"')
    parser.add_argument("--max-frames", type=int, help="Limit annotated frames per video for a smoke run")
    parser.add_argument("--dry-run", action="store_true", help="Check boxes/video metadata without loading SAM3")
    args = parser.parse_args()
    if args.checkpoint is None and (ROOT / "sam3.pt").is_file():
        args.checkpoint = ROOT / "sam3.pt"
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    jobs = collect_jobs(args)
    total = sum(len(boxes) for job in jobs for boxes in job.frames.values())
    for job in jobs:
        count = sum(len(boxes) for boxes in job.frames.values())
        print(f"{job.video.name}: {len(job.frames)} annotated frames, {count} visible boxes", flush=True)
    print(f"Total: {len(jobs)} videos, {total} masks to generate.", flush=True)
    if args.dry_run:
        return

    if sys.version_info < (3, 12):
        raise RuntimeError("Use a Python 3.12+ environment, as required by sam3/README.md.")
    if args.checkpoint and not args.checkpoint.is_file():
        raise ValueError(f"Checkpoint not found: {args.checkpoint}")
    source = args.sam3_dir.resolve()
    if not (source / "sam3/model_builder.py").is_file():
        raise ValueError(f"SAM3 source not found in {source}")
    sys.path.insert(0, str(source))

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and CUDA-enabled PyTorch are required for SAM3 inference.")
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    checkpoint_source = str(args.checkpoint.resolve()) if args.checkpoint else "Hugging Face"
    print(f"Loading SAM3 from {checkpoint_source} with instance interactivity enabled...", flush=True)
    model = build_sam3_image_model(
        device="cuda",
        bpe_path=str(source / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        checkpoint_path=str(args.checkpoint.resolve()) if args.checkpoint else None,
        load_from_HF=args.checkpoint is None,
        enable_inst_interactivity=True,
    )
    processor = Sam3Processor(model, device="cuda")
    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
           if torch.cuda.is_bf16_supported() else nullcontext())
    generated = 0
    with torch.inference_mode(), amp:
        for job in jobs:
            generated += process_video(job, args.output, model, processor)
    print(f"Saved {generated} masks to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
