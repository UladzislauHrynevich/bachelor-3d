"""Choice of video frames by sharpness ("sharp" mode of the video upload).

The video is split into equal segments like in the uniform mode, so the camera
path stays covered. Inside the middle half of each segment the sharpest frame
is taken (variance of the Laplacian). A frame is then dropped if the picture
has practically not changed since the previous kept one (camera standing still).

Sharpness is compared only between frames less than one step apart: they show
nearly the same content, and across a whole video the measure would prefer
textured objects to walls.
"""

import subprocess
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, BLOCK = 640, 360, 10
# Mean change of the small picture relative to its contrast. On a white wall
# the contrast is low, so noise alone exceeds the limit and the frame is kept.
DUPLICATE_LIMIT = 0.03


def sharpness(gray: np.ndarray) -> float:
    g = gray.astype(np.int16)
    laplacian = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
                 - 4 * g[1:-1, 1:-1])
    return float(laplacian.var())


def thumbnail(gray: np.ndarray) -> np.ndarray:
    return gray.reshape(HEIGHT // BLOCK, BLOCK, WIDTH // BLOCK, BLOCK).mean(
        axis=(1, 3), dtype=np.float32)


def measure_video(source: Path) -> tuple[np.ndarray, np.ndarray]:
    """Sharpness and a small grey picture of every frame."""
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(source),
        "-map", "0:v:0", "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area",
        "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ]
    scores, thumbnails = [], []
    size = WIDTH * HEIGHT
    with subprocess.Popen(command, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        while len(data := process.stdout.read(size)) == size:
            gray = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH)
            scores.append(sharpness(gray))
            thumbnails.append(thumbnail(gray))
    if process.returncode != 0 or not scores:
        raise RuntimeError("ffmpeg could not decode the video")
    return np.array(scores), np.array(thumbnails)


def is_duplicate(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = a - a.mean(), b - b.mean()  # overall brightness does not count
    return float(np.abs(a - b).mean()) < DUPLICATE_LIMIT * float(a.std())


def choose_frames(uniform: list[int], scores: np.ndarray,
                  thumbnails: np.ndarray) -> tuple[list[int], int]:
    """Indices to extract and the number of dropped duplicates.

    uniform: centres of the segments (video_service.select_frame_indices)."""
    total = len(scores)
    reach = int(total / max(len(uniform), 1) / 4)
    chosen, dropped = [], 0
    for centre in uniform:
        if centre >= total:  # the container promised more frames than it holds
            break
        start = max(0, centre - reach)
        window = scores[start:centre + reach + 1]
        # ties (a frozen picture) go to the frame closest to the centre
        best = min(np.flatnonzero(window == window.max()) + start,
                   key=lambda i: abs(int(i) - centre))
        if chosen and is_duplicate(thumbnails[chosen[-1]], thumbnails[best]):
            dropped += 1
            continue
        chosen.append(int(best))
    return chosen, dropped


def list_expression(indices: list[int]) -> str:
    """ffmpeg select expression for an arbitrary list of frames.

    The terms are added as a balanced tree: a plain a+b+c+... exceeds the
    depth limit of ffmpeg's parser at about 100 terms."""
    terms = [f"eq(n\\,{i})" for i in indices]
    while len(terms) > 1:
        terms = [f"({'+'.join(terms[i:i + 2])})" for i in range(0, len(terms), 2)]
    return terms[0]
