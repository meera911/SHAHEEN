#!/usr/bin/env python3
"""Render saved VideoGLaMM masks onto the source videos, without rerunning inference.

    python overlay_results.py
    python overlay_results.py --video "6. 6"

Writes H.264 MP4s to SDP-videoglamm/overlays/{videoglamm,comparison}/.
Prediction overlays retain the source dimensions; comparison videos show
SAM3 tracks and VideoGLaMM side by side with the caption and source frame ID.
Both preserve source FPS and available audio. SAM3 is shown only on frames
with a saved reference; unannotated frames are labelled explicitly.
"""

import argparse
import csv
import html
import json
import shutil
import subprocess
import tempfile
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PRED_COLOR = (220, 50, 220)  # BGR
TRACK_COLORS = ((40, 220, 80), (240, 190, 20), (20, 160, 240))
FONT = cv2.FONT_HERSHEY_SIMPLEX
BEGIN = "<!-- BEGIN VIDEO OVERLAYS -->"
END = "<!-- END VIDEO OVERLAYS -->"


def find_ffmpeg(explicit=None):
    candidates = [explicit, shutil.which("ffmpeg")]
    candidates.extend(Path("/home/basit/anaconda3/envs").glob("*/bin/ffmpeg"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        result = subprocess.run([str(candidate), "-hide_banner", "-encoders"],
                                capture_output=True, text=True)
        probe = Path(candidate).with_name("ffprobe")
        if result.returncode == 0 and "libx264 " in result.stdout and probe.is_file():
            return Path(candidate).resolve(), probe.resolve()
    raise RuntimeError("FFmpeg with libx264 and ffprobe is required; supply --ffmpeg /path/to/ffmpeg")


def probe_video(ffprobe, path, count_frames=False):
    command = [str(ffprobe), "-v", "error"]
    if count_frames:
        command.append("-count_frames")
    command.extend(["-show_streams", "-show_format", "-of", "json", str(path)])
    return json.loads(subprocess.check_output(command, text=True))


def validate_video(ffprobe, path, task, size, audio_expected):
    info = probe_video(ffprobe, path, count_frames=True)
    video = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
    count = int(video.get("nb_read_frames", video.get("nb_frames", -1)))
    fps = float(Fraction(video["avg_frame_rate"]))
    audio = any(stream["codec_type"] == "audio" for stream in info["streams"])
    if (count != task["frame_count"] or (video["width"], video["height"]) != size
            or abs(fps - task["fps"]) > 0.001 or video["codec_name"] != "h264"
            or audio != audio_expected):
        raise RuntimeError(f"Output validation failed for {path}: {video}")
    return dict(frames=count, fps=fps, width=size[0], height=size[1],
                codec=video["codec_name"], audio=audio)


class Encoder:
    def __init__(self, ffmpeg, ffprobe, source, target, task, size, audio, crf):
        self.target, self.task, self.size = target, task, size
        self.ffprobe, self.audio = ffprobe, audio
        target.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = target.with_name(target.stem + ".rendering.mp4")
        self.log = tempfile.TemporaryFile(mode="w+b")
        rate = str(Fraction(str(task["fps"])).limit_denominator(100000))
        command = [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
            "-r", rate, "-i", "pipe:0", "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0?", "-map_metadata", "1",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", "2", "-vsync", "0",
            "-c:a", "aac", "-b:a", "128k",
            "-t", f"{task['frame_count'] / task['fps']:.9f}",
            "-movflags", "+faststart", str(self.temporary),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                        stdout=subprocess.DEVNULL, stderr=self.log)
        self.frames = 0
        self.finished = False

    def __enter__(self):
        return self

    def error(self):
        self.log.seek(0)
        return self.log.read().decode("utf-8", errors="replace")[-6000:]

    def write(self, frame):
        if frame.shape != (self.size[1], self.size[0], 3) or frame.dtype != np.uint8:
            raise ValueError("Incorrect video frame shape or dtype")
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as error:
            self.process.wait()
            raise RuntimeError(f"FFmpeg failed: {self.error()}") from error
        self.frames += 1

    def finish(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError(f"FFmpeg failed: {self.error()}")
        if self.frames != self.task["frame_count"]:
            raise RuntimeError("Not all source frames were written")
        info = validate_video(self.ffprobe, self.temporary, self.task, self.size, self.audio)
        self.temporary.replace(self.target)
        self.finished = True
        return info

    def __exit__(self, *exc):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        self.log.close()


def tint(image, mask, color, alpha):
    if np.any(mask):
        image[mask] = ((1 - alpha) * image[mask] + alpha * np.asarray(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)


def caption_lines(text, width, scale=0.68):
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and cv2.getTextSize(candidate, FONT, scale, 1)[0][0] > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def make_comparison(task, frame, reference, prediction, lines, panel_width, objects, score):
    panel_height = round(task["height"] * panel_width / task["width"])
    panel_height += panel_height % 2
    header = 64 + 28 * len(lines)
    label_height, footer = 44, 48
    canvas = np.full((header + label_height + panel_height + footer, panel_width * 2, 3),
                     25, dtype=np.uint8)
    cv2.putText(canvas, f"Video {task['video_id']}  |  Frame {frame:06d}  |  {frame / task['fps']:.2f} s",
                (20, 32), FONT, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
    for index, line in enumerate(lines):
        cv2.putText(canvas, line, (20, 68 + index * 28), FONT, 0.68,
                    (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SAM3 reference masks", (20, header + 29), FONT, 0.75,
                (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "VideoGLaMM prediction", (panel_width + 20, header + 29),
                FONT, 0.75, PRED_COLOR, 1, cv2.LINE_AA)
    y = header + label_height
    canvas[y:y + panel_height, :panel_width] = cv2.resize(reference, (panel_width, panel_height),
                                                        interpolation=cv2.INTER_AREA)
    canvas[y:y + panel_height, panel_width:] = cv2.resize(prediction, (panel_width, panel_height),
                                                        interpolation=cv2.INTER_AREA)
    legend_y = y + panel_height + 30
    if objects:
        x = 20
        for obj in task["tracks"]:
            label = f"Track {obj['track_id']}: {obj['label']}"
            color = TRACK_COLORS[obj["track_id"] % len(TRACK_COLORS)]
            cv2.putText(canvas, label, (x, legend_y), FONT, 0.6, color, 1, cv2.LINE_AA)
            x += cv2.getTextSize(label, FONT, 0.6, 1)[0][0] + 30
    else:
        cv2.putText(canvas, "No SAM3 annotation for this frame", (20, legend_y),
                    FONT, 0.6, (190, 190, 190), 1, cv2.LINE_AA)
    metric = f"Union IoU: {100 * score:.1f}%" if score is not None else "Union IoU: N/A (unannotated frame)"
    cv2.putText(canvas, "Magenta: predicted foreground  |  " + metric,
                (panel_width + 20, legend_y), FONT, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    return canvas


def overlay_section(output, tasks, report_dir):
    index = output / "overlays/index.json"
    if not index.is_file():
        return ""
    entries = {entry["video_id"]: entry for entry in json.loads(index.read_text())["videos"]}
    result = BEGIN + "\n<section><h2>Video overlays</h2>"
    result += "<p>Comparison videos show SAM3 masks on the left and VideoGLaMM predictions on the right. "
    result += "Caption, source frame and frame-level union IoU are shown. Original-resolution prediction overlays are also available.</p>"
    result += "<style>video.overlay{width:100%;max-width:1920px;display:block;margin:12px 0 28px}</style>"
    for task in tasks:
        entry = entries.get(task["video_id"])
        if not entry:
            continue
        prefix = "../" if report_dir == output / "comparison" else ""
        comparison = prefix + entry["comparison"]
        prediction = prefix + entry["prediction"]
        result += f"<h3>{html.escape(task['video_id'])}</h3>"
        result += (f"<p><a href='{quote(prediction)}'>Full-resolution VideoGLaMM overlay</a> · "
                   f"<a href='{quote(comparison)}'>Comparison MP4</a></p>"
                   f"<video class='overlay' controls preload='none' playsinline src='{quote(comparison)}'></video>")
    return result + "</section>\n" + END


def main():
    from videoglamm_sdp import selected_tasks, read_reference, load_mask, save_json

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=ROOT / "SDP-videoglamm/tasks.json")
    parser.add_argument("--output", type=Path, default=ROOT / "SDP-videoglamm")
    parser.add_argument("--video", action="append")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--panel-width", type=int, default=960)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output, args.tasks = args.output.resolve(), args.tasks.resolve()
    if not 0 < args.alpha < 1 or args.panel_width < 480 or args.panel_width % 2 or not 0 <= args.crf <= 51:
        parser.error("Use 0 < alpha < 1, an even panel width >= 480, and CRF between 0 and 51")
    tasks = selected_tasks(args)
    ffmpeg, ffprobe = find_ffmpeg(args.ffmpeg)
    cv2.setNumThreads(2)
    root = args.output / "overlays"
    frame_scores = {}
    with (args.output / "comparison/per_frame.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["reference"] == "union":
                frame_scores[(row["video_id"], int(row["frame"]))] = float(row["iou"])
    index_path = root / "index.json"
    previous = json.loads(index_path.read_text())["videos"] if index_path.is_file() else []
    entries = {entry["video_id"]: entry for entry in previous}
    for task in tasks:
        name = task["video_id"]
        references = read_reference(Path(task["reference_root"]), name)
        shape = (task["height"], task["width"])
        lines = caption_lines(task["caption"], args.panel_width * 2 - 40)
        example = make_comparison(task, 0, np.zeros((*shape, 3), np.uint8),
                                  np.zeros((*shape, 3), np.uint8), lines,
                                  args.panel_width, [], None)
        compare_size = (example.shape[1], example.shape[0])
        prediction_path = root / "videoglamm" / f"{name}.mp4"
        comparison_path = root / "comparison" / f"{name}.mp4"
        info = probe_video(ffprobe, task["video"])
        audio = any(stream["codec_type"] == "audio" for stream in info["streams"])
        settings = dict(alpha=args.alpha, crf=args.crf, panel_width=args.panel_width)
        old = entries.get(name)
        if old and old.get("settings") == settings and prediction_path.is_file() and comparison_path.is_file() and not args.overwrite:
            print(f"{name}: overlays already exist", flush=True)
            continue
        capture = cv2.VideoCapture(task["video"])
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open {task['video']}")
            with ExitStack() as stack:
                pred_encoder = stack.enter_context(Encoder(ffmpeg, ffprobe, task["video"], prediction_path,
                                                            task, (task["width"], task["height"]), audio, args.crf))
                compare_encoder = stack.enter_context(Encoder(ffmpeg, ffprobe, task["video"], comparison_path,
                                                               task, compare_size, audio, args.crf))
                for frame in range(task["frame_count"]):
                    ok, bgr = capture.read()
                    if not ok or bgr.shape[:2] != shape:
                        raise RuntimeError(f"{name}: cannot decode source frame {frame}")
                    mask = load_mask(args.output / name / "masks" / f"frame_{frame:06d}.png", shape)
                    prediction = bgr.copy()
                    tint(prediction, mask, PRED_COLOR, args.alpha)
                    reference = bgr.copy()
                    objects = references.get(frame, [])
                    for obj in objects:
                        tint(reference, load_mask(obj["path"], shape),
                             TRACK_COLORS[obj["track_id"] % len(TRACK_COLORS)], args.alpha)
                    comparison = make_comparison(task, frame, reference, prediction, lines,
                                                  args.panel_width, objects, frame_scores.get((name, frame)))
                    pred_encoder.write(prediction)
                    compare_encoder.write(comparison)
                    if (frame + 1) % 150 == 0:
                        print(f"{name}: rendered {frame + 1}/{task['frame_count']} frames", flush=True)
                prediction_info = pred_encoder.finish()
                comparison_info = compare_encoder.finish()
        finally:
            capture.release()
        entries[name] = dict(video_id=name, caption=task["caption"], settings=settings,
                             prediction=prediction_path.relative_to(args.output).as_posix(),
                             comparison=comparison_path.relative_to(args.output).as_posix(),
                             prediction_info=prediction_info, comparison_info=comparison_info)
        save_json(index_path, dict(videos=list(entries.values())))
        print(f"{name}: saved and verified both overlay videos", flush=True)
    all_tasks = json.loads(args.tasks.read_text())["tasks"]
    gallery = ("<!doctype html><meta charset='utf-8'><title>Video mask overlays</title>"
               "<style>body{font:16px system-ui;margin:32px;color:#17202a}a{color:#1767b2}</style>"
               "<h1>Video mask overlays</h1>" + overlay_section(args.output, all_tasks, root))
    # The gallery itself is one directory below the output root.
    gallery = gallery.replace("href='overlays/", "href='").replace("src='overlays/", "src='")
    (root / "index.html").write_text(gallery, encoding="utf-8")
    report = args.output / "comparison/report.html"
    if report.is_file():
        content = report.read_text(encoding="utf-8")
        section = overlay_section(args.output, all_tasks, report.parent)
        if BEGIN in content and END in content:
            before, rest = content.split(BEGIN, 1)
            _, after = rest.split(END, 1)
            content = before + section + after
        else:
            content += "\n" + section
        report.write_text(content, encoding="utf-8")
    print(f"Overlay gallery: {root / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
