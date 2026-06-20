from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "datasets" / "imagenet-1k" / "val"


def main() -> None:
    if not VAL_DIR.exists():
        raise SystemExit(f"Missing {VAL_DIR}")
    class_dirs = sorted(p for p in VAL_DIR.iterdir() if p.is_dir())
    print(f"class_dirs={len(class_dirs)}")
    if len(class_dirs) != 1000:
        raise SystemExit("ImageNet-1K val should contain 1000 class directories.")
    print("ImageNet-1K val layout looks OK.")


if __name__ == "__main__":
    main()
