"""Locate the bundled engine and commit JSON checkpoints atomically."""
import os
import json
from pathlib import Path
import sys
import time

BUNDLE = Path(os.environ.get("LEGACY_ASSISTED_STUDY", Path(__file__).resolve().parents[1] / "study")).resolve()
sys.path.extend([str(BUNDLE / "engine"), str(BUNDLE)])

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for attempt in range(20):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)
