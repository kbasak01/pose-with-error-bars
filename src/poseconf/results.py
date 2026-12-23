"""Reading and writing the JSON files in `results/`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _encode(value: Any) -> Any:
    """Replace infinities with the strings "inf" / "-inf"; refuse NaN."""
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("NaN in a result object")
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_encode(item) for item in value]
    return value


def _decode(value: Any) -> Any:
    if value in ("inf", "-inf"):
        return float(value)
    if isinstance(value, dict):
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def write_result_json(path: str | Path, obj: dict[str, Any]) -> Path:
    """Write a result as JSON. A top-level `rows` list gets one line per row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = _encode(obj)
    rows = obj.get("rows")
    text = json.dumps({**obj, "rows": ["@ROWS@"]} if rows else obj, indent=2, allow_nan=False)
    if rows:
        lines = ",\n    ".join(json.dumps(row, allow_nan=False) for row in rows)
        text = text.replace('"@ROWS@"', lines)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_result(path: str | Path) -> dict[str, Any]:
    """Read a file written by `write_result_json`, with the infinities restored."""
    return _decode(json.loads(Path(path).read_text(encoding="utf-8")))
