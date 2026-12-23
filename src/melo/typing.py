"""Shared type aliases for the mELO public API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["Names", "Numbers", "Times", "MatrixLike", "TeamLike"]

Names = Sequence[str] | np.ndarray
Numbers = Sequence[float] | np.ndarray
Times = Any
MatrixLike = Any
TeamLike = Any
