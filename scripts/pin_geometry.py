"""Shared dowel blind-bore dimensions, in millimeters (overridable via env)."""

import os


def _env_float(name, default):
    raw = os.environ.get(name)
    return default if raw in (None, "") else float(raw)


DOWEL_DIAMETER = _env_float("LABEL_DOWEL_DIAMETER", None)
DOWEL_LENGTH = _env_float("LABEL_DOWEL_LENGTH", None)
DIAMETER = _env_float("LABEL_PIN_DIAMETER", 8.1)
DEPTH = _env_float("LABEL_PIN_DEPTH", 16.5)
PAIR_MIN_DISTANCE = 35.0
MIN_WALL = _env_float("LABEL_PIN_MIN_WALL", 1.3)
PREFERRED_WALL = max(2.0, MIN_WALL)
BETWEEN_BORES = 2.0

