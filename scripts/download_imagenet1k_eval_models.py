from pathlib import Path

import timm


ROOT = Path(__file__).resolve().parents[1]
MODEL_LIST = ROOT / "models" / "model_lists" / "imagenet1k_eval_models.txt"


def main() -> None:
    models = [line.strip() for line in MODEL_LIST.read_text().splitlines() if line.strip() and not line.startswith("#")]
    for name in models:
        print(f"Downloading/checking {name}", flush=True)
        timm.create_model(name, pretrained=True)
    print(f"Downloaded/checked {len(models)} models.", flush=True)


if __name__ == "__main__":
    main()
