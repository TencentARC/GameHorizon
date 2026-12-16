"""Lossless, disk-backed RGB frames; resident memory stays independent of length."""

from collections.abc import Sequence
from pathlib import Path
import tempfile

import numpy as np


class DiskFrameBuffer(Sequence):
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self._file = tempfile.TemporaryFile(dir=directory, suffix=".frames.tmp")
        self._shape = None
        self._frame_bytes = 0
        self._count = 0

    def append(self, frame):
        frame = np.asarray(frame, dtype=np.uint8)
        if self._shape is None:
            self._shape = frame.shape
            self._frame_bytes = frame.nbytes
        if frame.shape != self._shape:
            raise ValueError("Frame dimensions changed within an episode")
        self._file.seek(0, 2)
        self._file.write(frame.tobytes())
        self._count += 1

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._count))]
        if index < 0:
            index += self._count
        if index < 0 or index >= self._count:
            raise IndexError(index)
        self._file.seek(index * self._frame_bytes)
        return np.frombuffer(self._file.read(self._frame_bytes), dtype=np.uint8).reshape(self._shape)

    def close(self):
        self._file.close()

    def __del__(self):
        if hasattr(self, "_file"):
            self._file.close()
