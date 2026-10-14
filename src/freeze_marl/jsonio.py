import json
import math
from pathlib import Path


def nan_to_none(value):
    """NaN is not valid JSON; store it as null."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: nan_to_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [nan_to_none(v) for v in value]
    return value


def write_json(path: str | Path, data, indent: int = 2) -> None:
    Path(path).write_text(json.dumps(nan_to_none(data), indent=indent, allow_nan=False))
