"""On-demand frame decoding from the long gameplay videos, by ABSOLUTE timestamp.

Unlike the old VPT path (frame_index/20fps), the final corpus sub-samples frames
at a variable rate and locates them by timestamp, so we seek to the playback
position `video_time = timestamp_ns/1e9 - video_start_epoch`. Decoded frames are
returned as base64 JPEG data URLs, cached across items/variants.
"""
from __future__ import annotations

import base64
import subprocess
import threading
from typing import List, Sequence

_CACHE: dict = {}
_LOCK = threading.Lock()


def frame_data_url_at(video_path: str, t_sec: float, max_side: int = 256, quality: int = 4) -> str:
    """Decode one frame at playback time `t_sec` to a base64 JPEG data URL.

    Thread-safe + cached. max_side caps the longer edge; quality is ffmpeg mjpeg
    -q:v (2=best..31=worst)."""
    key = (video_path, round(t_sec, 3), max_side)
    with _LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(t_sec, 0.0)}", "-i", video_path,
        "-frames:v", "1",
        "-vf", f"scale='if(gt(iw,ih),{max_side},-1)':'if(gt(iw,ih),-1,{max_side})'",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", str(quality), "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        out = b""
    url = "data:image/jpeg;base64," + base64.b64encode(out).decode("ascii") if out else ""
    with _LOCK:
        _CACHE[key] = url
    return url


def sample_positions(start: int, end: int, k: int) -> List[int]:
    """Uniformly sample up to k positions in [start, end] (both ends aligned)."""
    n = end - start + 1
    if k <= 0 or n <= 0:
        return []
    if n <= k:
        return list(range(start, end + 1))
    return [start + round(i * (n - 1) / (k - 1)) for i in range(k)]


def cache_size() -> int:
    with _LOCK:
        return len(_CACHE)
