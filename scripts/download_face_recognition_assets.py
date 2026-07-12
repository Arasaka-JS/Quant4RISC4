#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FACENET_ROOT = ROOT / "facenet_pytorch"
DEFAULT_DATASET = ROOT / "datasets" / "lfw"
DEFAULT_HF_HOME = ROOT / "models" / "hf_home"
DEFAULT_TORCH_HOME = ROOT / "models" / "torch_home"
FACENET_REPO = "https://github.com/timesler/facenet-pytorch.git"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/check facenet-pytorch models and LFW pairs data.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="LFW dataset root")
    parser.add_argument("--image-set", default="funneled", choices=("original", "funneled", "deepfunneled"))
    parser.add_argument("--split", default="10fold", choices=("10fold", "train", "test"))
    parser.add_argument("--pretrained", nargs="+", default=["vggface2", "casia-webface"], choices=("vggface2", "casia-webface"))
    parser.add_argument("--clone-facenet", action="store_true", help="Clone facenet-pytorch into facenet_pytorch/ if missing")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--skip-data", action="store_true")
    return parser.parse_args()


def ensure_facenet_source(clone: bool) -> None:
    if FACENET_ROOT.exists():
        return
    if not clone:
        print(
            f"facenet_pytorch directory not found at {FACENET_ROOT}. "
            "Run with --clone-facenet or install facenet-pytorch in the active environment.",
            flush=True,
        )
        return
    print(f"Cloning {FACENET_REPO} to {FACENET_ROOT}", flush=True)
    subprocess.run(["git", "clone", FACENET_REPO, str(FACENET_ROOT)], check=True)


def import_facenet():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if FACENET_ROOT.exists() and str(FACENET_ROOT) not in sys.path:
        sys.path.insert(0, str(FACENET_ROOT))
    from facenet_pytorch import InceptionResnetV1

    return InceptionResnetV1


def download_models(names: list[str]) -> None:
    InceptionResnetV1 = import_facenet()
    for name in names:
        print(f"Downloading/checking InceptionResnetV1 pretrained={name}", flush=True)
        InceptionResnetV1(pretrained=name).eval()
    print(f"Downloaded/checked {len(names)} face recognition models.", flush=True)


def download_lfw(dataset: Path, split: str, image_set: str) -> None:
    from torchvision.datasets import LFWPairs
    from torchvision import transforms

    dataset.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor()])
    data = LFWPairs(root=str(dataset), split=split, image_set=image_set, transform=transform, download=True)
    print(f"Downloaded/checked LFW pairs: root={dataset} split={split} image_set={image_set} pairs={len(data)}", flush=True)


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_TORCH_HOME))
    DEFAULT_HF_HOME.mkdir(parents=True, exist_ok=True)
    DEFAULT_TORCH_HOME.mkdir(parents=True, exist_ok=True)

    ensure_facenet_source(args.clone_facenet)
    if not args.skip_models:
        download_models(args.pretrained)
    if not args.skip_data:
        download_lfw(args.dataset, args.split, args.image_set)


if __name__ == "__main__":
    main()
