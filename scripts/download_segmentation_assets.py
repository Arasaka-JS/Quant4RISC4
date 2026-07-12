#!/usr/bin/env python3
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SMP_ROOT = ROOT / "segmentation_models.pytorch"
DATASET_DIR = ROOT / "datasets" / "coco8-seg"
DATASET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip"
HF_HOME = ROOT / "models" / "hf_home"
TORCH_HOME = ROOT / "models" / "torch_home"
MODEL_DIR = ROOT / "models" / "segmentation_models"

os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("TORCH_HOME", str(TORCH_HOME))

if str(SMP_ROOT) not in sys.path:
    sys.path.insert(0, str(SMP_ROOT))

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.datasets import SimpleOxfordPetDataset


OXFORD_PET_DIR = ROOT / "datasets" / "oxford-pet"
OXFORD_PET_UNETPP_REPO = "oripaklak/oxford-pet-segmentation"
OXFORD_PET_FPN_REPO = "lynton1980/oxford-pet-segmentation"


def checkpoint_name(arch: str, encoder: str, encoder_weights: str, num_classes: int) -> str:
    weights = encoder_weights or "none"
    return f"{arch}_{encoder}_{weights}_classes{num_classes + 1}.pth".replace("/", "_")


def ensure_coco8_seg() -> None:
    if (DATASET_DIR / "images" / "val").exists() and (DATASET_DIR / "labels" / "val").exists():
        print(f"Dataset ready at {DATASET_DIR}", flush=True)
        return

    DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
    archive = DATASET_DIR.parent / "coco8-seg.zip"
    print(f"Downloading {DATASET_URL} to {archive}", flush=True)
    urllib.request.urlretrieve(DATASET_URL, archive)
    print(f"Extracting {archive} to {DATASET_DIR.parent}", flush=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(DATASET_DIR.parent)
    print(f"Dataset ready at {DATASET_DIR}", flush=True)


def ensure_oxford_pet() -> None:
    if (OXFORD_PET_DIR / "images").exists() and (OXFORD_PET_DIR / "annotations" / "trimaps").exists():
        print(f"Oxford Pet dataset ready at {OXFORD_PET_DIR}", flush=True)
        return
    OXFORD_PET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Oxford Pet dataset to {OXFORD_PET_DIR}", flush=True)
    SimpleOxfordPetDataset.download(str(OXFORD_PET_DIR))
    print(f"Oxford Pet dataset ready at {OXFORD_PET_DIR}", flush=True)


def ensure_smp_models() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    TORCH_HOME.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    num_classes = 80
    model_specs = (("unet", "resnet34", "imagenet"), ("unetplusplus", "resnet34", "imagenet"))
    for arch, encoder, encoder_weights in model_specs:
        output_path = MODEL_DIR / checkpoint_name(arch, encoder, encoder_weights, num_classes)
        print(f"Downloading/checking SMP {arch} encoder={encoder} weights={encoder_weights}", flush=True)
        model = smp.create_model(
            arch=arch,
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes + 1,
        )
        torch.save(
            {
                "arch": arch,
                "encoder": encoder,
                "encoder_weights": encoder_weights,
                "num_classes": num_classes,
                "in_channels": 3,
                "state_dict": model.state_dict(),
                "smp_version": getattr(smp, "__version__", ""),
            },
            output_path,
        )
        print(f"Model checkpoint ready at {output_path}", flush=True)

    for repo_id in (OXFORD_PET_UNETPP_REPO, OXFORD_PET_FPN_REPO):
        local_dir = MODEL_DIR / repo_id.replace("/", "_")
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading/checking HF SMP model {repo_id}", flush=True)
        model = smp.from_pretrained(repo_id)
        model.save_pretrained(local_dir)
        torch.save(
            {
                "hub_model": repo_id,
                "state_dict": model.state_dict(),
                "smp_version": getattr(smp, "__version__", ""),
            },
            local_dir / "model_state_dict.pth",
        )
        print(f"HF model ready at {local_dir}", flush=True)
    print(f"Model cache ready under HF_HOME={HF_HOME} TORCH_HOME={TORCH_HOME}", flush=True)


def main() -> None:
    ensure_coco8_seg()
    ensure_oxford_pet()
    ensure_smp_models()


if __name__ == "__main__":
    main()
