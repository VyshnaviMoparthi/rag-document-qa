"""Embedder interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

Vector = npt.NDArray[np.float32]
Matrix = npt.NDArray[np.float32]


class Embedder(Protocol):
    @property
    def name(self) -> str:
        """Stable id stored with the index, so a model change is caught on load."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> Matrix:
        """Return an (n, dim) float32 matrix of L2-normalised rows."""


def l2_normalize(matrix: Matrix) -> Matrix:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)
