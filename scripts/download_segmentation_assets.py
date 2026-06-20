#!/usr/bin/env python3
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ULTRALYTICS_ROOT = ROOT / "ultralytics"
MODEL_DIR = ROOT / "models" / "ultralytics"
DATA_YAML = ULTRALYTICS_ROOT / "ultralytics" / "cfg" / "datasets" / "coco8-seg.yaml"
ULTRALYTICS_CONFIG = ROOT / "models" / "ultralytics_config"

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG))
os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")

if str(ULTRALYTICS_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRALYTICS_ROOT))

import ultralytics.data.utils as ultralytics_data_utils
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ultralytics_data_utils.check_font = lambda *_, **__: None

    print(f"Downloading/checking dataset from {DATA_YAML}", flush=True)
    data = check_det_dataset(str(DATA_YAML), autodownload=True)
    print(f"Dataset ready at {data['path']}", flush=True)

    model_path = MODEL_DIR / "yolo26n-seg.pt"
    print(f"Downloading/checking model {model_path}", flush=True)
    YOLO(str(model_path), task="segment")
    print(f"Model ready at {model_path}", flush=True)


if __name__ == "__main__":
    main()
