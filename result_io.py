"""Publish a completion record only after all metrics are serializable."""
import json
from pathlib import Path


def save_result(path, result):
    path = Path(path)
    data = json.dumps(result, allow_nan=False)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(data, encoding="utf-8")
    try:
        temp.replace(path)
    except OSError as error:
        if getattr(error, "winerror", None) != 650 or path.exists():
            raise
        # Some Windows virtual drives cannot rename a file. Never replace
        # an existing result in this fallback.
        with path.open("x", encoding="utf-8") as handle:
            handle.write(data)
        temp.unlink()
