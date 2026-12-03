"""CPU-only, bounded media preparation. This module never initializes CUDA."""
import json
import subprocess
import sys
from pathlib import Path


def write_json(path, value):
    target = Path(path)
    temporary = target.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(target)


def stage(job, text, **extra):
    write_json(job['progress'], dict(stage=text, **extra))


def paint(image, record, frame, flags, detections=()):
    from PIL import Image, ImageDraw
    image = image.copy()
    tracks = record.get('tracks', [])
    if flags.get('object_id') is not None:
        tracks = [t for t in tracks if t == int(flags['object_id'])]
    draw = ImageDraw.Draw(image)
    root = record.get('mask_root')
    for track in tracks if root else []:
        path = Path(root) / f'track_{track}' / f'frame_{frame:06d}.png'
        if not path.is_file():
            continue
        with Image.open(path) as source:
            mask = source.convert('L').resize(image.size, Image.Resampling.NEAREST)
        bbox = mask.getbbox()
        if not bbox:
            continue
        if flags.get('masks'):
            image = Image.composite(Image.new('RGB', image.size, '#1E73BE'), image, mask.point(lambda v: 77 if v else 0))
            draw = ImageDraw.Draw(image)
        if flags.get('boxes'):
            draw.rectangle(bbox, outline='#1E73BE', width=2)
        if flags.get('ids'):
            x, y = bbox[:2]
            draw.rectangle((x, max(0, y - 18), x + 65, max(0, y - 18) + 18), fill='#0A4D8C')
            draw.text((x + 4, max(0, y - 18) + 2), f'Track {track}', fill='white')
    if flags.get('labels'):
        timestamp = frame / record['fps']
        for event in detections:
            if event.get('start_time') is not None and event['start_time'] <= timestamp <= event['end_time']:
                text = 'Potential violation - reviewer annotation'
                draw.rectangle((8, 8, min(image.width - 8, 360), 32), fill='#F59E0B')
                draw.text((14, 13), text, fill='#14213D')
    return image


def probe(job):
    import cv2
    from PIL import Image
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(job['source'])
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not cap.isOpened() or not 0 < fps <= 240:
        raise ValueError('This file could not be decoded as a supported video.')
    frames = 0
    first = None
    while cap.grab():
        if frames == 0:
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError('The first video frame could not be decoded.')
            first = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        frames += 1
        if frames > job['max_frames'] or frames / fps > job['max_duration']:
            cap.release()
            raise ValueError(f'Video exceeds the {job["max_duration"]}-second / {job["max_frames"]}-frame limit.')
    cap.release()
    if frames < 5:
        raise ValueError('Upload a video with at least five decodable frames.')
    width, height = first.size
    first.thumbnail((640, 360))
    first.save(job['thumbnail'])
    write_json(job['result'], dict(fps=fps, frame_count=frames, width=width, height=height,
        duration=frames / fps, tracks=[], mask_root=None, overlay_path=None,
        preview_path=None, thumbnail=job['thumbnail']))


def frame_image(job):
    import cv2
    from PIL import Image
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(job['source'])
    try:
        for _ in range(job['frame'] + 1):
            if not cap.grab():
                raise ValueError('This evidence frame could not be decoded.')
        ok, bgr = cap.retrieve()
        if not ok:
            raise ValueError('This evidence frame is unavailable.')
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        image.thumbnail((960, 540))
        paint(image, job['record'], job['frame'], job['flags'], job.get('detections', [])).save(job['destination'], quality=88)
    finally:
        cap.release()


def render(job):
    import cv2
    import imageio_ffmpeg
    from PIL import Image
    cv2.setNumThreads(2)
    record = job['record']
    cap = cv2.VideoCapture(job['source'])
    width = min(960, record['width']) // 2 * 2
    height = int(width * record['height'] / record['width']) // 2 * 2
    target = Path(job['destination'])
    temporary = target.with_suffix('.partial.mp4')
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
        '-filter_threads', '1', '-filter_complex_threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{width}x{height}', '-r', str(record['fps']), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
        '-preset', 'veryfast', '-crf', '25', '-threads', '1', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for index in range(record['frame_count']):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f'Unable to decode source frame {index}.')
            image = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (width, height)), cv2.COLOR_BGR2RGB))
            image = paint(image, record, index, job.get('flags', {}), job.get('detections', []))
            encoder.stdin.write(image.tobytes())
            if index % 30 == 0:
                stage(job, 'Preparing playable evidence', frames_done=index + 1, frames_total=record['frame_count'])
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise ValueError('The playable preview could not be encoded.')
        temporary.replace(target)
        write_json(job['result'], dict(path=str(target)))
    finally:
        cap.release()
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()


if __name__ == '__main__':
    import os
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'threads;2'
    job = json.loads(Path(sys.argv[2]).read_text())
    try:
        {'probe': probe, 'frame': frame_image, 'render': render}[sys.argv[1]](job)
    except Exception as exc:
        write_json(job['result'], dict(error=str(exc)))
        raise
