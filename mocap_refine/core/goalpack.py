"""Goal pack: sampled video frames for the segments the agent is judging. No Blender.

The animation frame numbers map to video time through the trim the user applied in
RGB MoCap: video_time = start_seconds + (frame - first_frame) / fps.
Frames are pulled with ffmpeg at small size, only for the requested frames.
"""

import os
import shutil
import subprocess


def frame_to_video_time(frame, first_frame, fps, start_seconds):
    return start_seconds + (frame - first_frame) / fps


def sample_frames(frames, first_frame, fps, start_seconds, per_segment=3):
    """Pick a few evenly spaced frames inside each [start, end] segment."""
    picked = []
    for seg in frames:
        a, b = int(seg[0]), int(seg[1])
        if b < a:
            a, b = b, a
        if per_segment <= 1 or b == a:
            picks = [a]
        else:
            step = (b - a) / (per_segment - 1)
            picks = sorted({int(round(a + i * step)) for i in range(per_segment)})
        picked.extend(picks)
    unique = sorted(set(picked))
    return [(f, frame_to_video_time(f, first_frame, fps, start_seconds)) for f in unique]


def ffmpeg_command(video, t_seconds, out_path, width=480):
    """One still frame at time t, downscaled. Seek before input for speed."""
    return ['ffmpeg', '-v', 'error', '-y', '-ss', f'{t_seconds:.3f}', '-i', video,
            '-frames:v', '1', '-vf', f'scale={width}:-2', out_path]


def extract(video, samples, out_dir, width=480, runner=None):
    """Write one jpg per sample. Returns list of (frame, path). runner is injectable for tests."""
    if shutil.which('ffmpeg') is None and runner is None:
        raise RuntimeError('ffmpeg not found on PATH')
    os.makedirs(out_dir, exist_ok=True)
    run = runner or (lambda cmd: subprocess.run(cmd, check=True, capture_output=True))
    out = []
    for frame, t in samples:
        path = os.path.join(out_dir, f'frame_{frame:05d}.jpg')
        run(ffmpeg_command(video, t, path, width))
        out.append((frame, path))
    return out
