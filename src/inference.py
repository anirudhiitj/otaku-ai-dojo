"""
Inference with Test-Time Augmentation (TTA) - OTAKU AI DOJO
Generates softmax probability arrays over all 630 classes for each test image.
Saves both label_id predictions and raw probabilities (for ensembling).

Usage:
  python src/inference.py \
      --data_dir /kaggle/input/otaku-ai-dojo \
      --label_map eda_output/label_map.json \
      --checkpoint runs/convnext_large/best_model.pth \
      --model convnext_large \
      --img_size 384 \
      --tta_n 7 \
      --output_dir runs/convnext_large
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
from dataset import AnimeTestDataset, build_tta_transforms, build_val_transforms
from model import build_model, load_checkpoint


# ------------------------------------------------------------------------------
# Single-pass inference
# ------------------------------------------------------------------------------

@torch.no_grad()
def run_inference(model, loader, device) -> tuple[list[str], np.ndarray]:
    """Returns (image_ids, softmax_probs of shape [N, num_classes])."""
    model.eval()
    all_ids = []
    all_probs = []

    for imgs, img_ids in tqdm(loader, desc="Inference", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        with autocast():
            logits = model(imgs)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_ids.extend(img_ids)

    return all_ids, np.concatenate(all_probs, axis=0)


# ------------------------------------------------------------------------------
# TTA Inference
# ------------------------------------------------------------------------------

@torch.no_grad()
def run_tta_inference(
    model, test_dir: str, img_size: int, batch_size: int, num_workers: int, device,
) -> tuple[list[str], np.ndarray]:
    """
    Runs multiple augmented forward passes and averages softmax probabilities.
    Returns (image_ids, averaged_probs of shape [N, num_classes]).
    """
    tta_transforms = build_tta_transforms(img_size)
    all_ids = None
    accumulated_probs = None

    for i, tfm in enumerate(tta_transforms):
        ds = AnimeTestDataset(test_dir, transform=tfm)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )
        ids, probs = run_inference(model, loader, device)
        if accumulated_probs is None:
            all_ids = ids
            accumulated_probs = probs
        else:
            accumulated_probs += probs
        print(f"  TTA pass {i + 1}/{len(tta_transforms)} done")

    return all_ids, accumulated_probs / len(tta_transforms)


# ------------------------------------------------------------------------------
# Submission generation
# ------------------------------------------------------------------------------

def probs_to_submission(
    image_ids: list[str],
    probs: np.ndarray,
    id2label: dict,
    output_path: str,
):
    """Convert averaged probabilities -> argmax -> label_id -> CSV."""
    pred_indices = probs.argmax(axis=1)
    # id2label keys may be ints or str depending on JSON serialization
    label_ids = [id2label.get(str(idx), id2label.get(idx, idx)) for idx in pred_indices]

    df = pd.DataFrame({"id": image_ids, "label_id": label_ids})
    df.to_csv(output_path, index=False)
    print(f"Submission saved -> {output_path}  ({len(df)} rows)")
    return df


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- Label map --------------------------------------------------
    with open(args.label_map) as f:
        maps = json.load(f)
    id2label = maps["id2label"]
    num_classes = len(maps["label2id"])

    # -- Model ------------------------------------------------------
    model = build_model(
        model_key=args.model,
        num_classes=num_classes,
        pretrained=False,
        img_size=args.img_size,
    )
    model = load_checkpoint(model, args.checkpoint, device=str(device))
    model = model.to(device)

    test_dir = str(Path(args.data_dir) / "test")

    # -- TTA or standard inference ----------------------------------
    if args.tta_n > 1:
        print(f"Running TTA inference (n={args.tta_n} passes)...")
        # Use only first tta_n transforms
        from dataset import build_tta_transforms as _btta
        all_tfms = _btta(args.img_size)[:args.tta_n]

        all_ids = None
        accumulated = None
        for i, tfm in enumerate(all_tfms):
            ds = AnimeTestDataset(test_dir, transform=tfm)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
            ids, probs = run_inference(model, loader, device)
            if accumulated is None:
                all_ids = ids
                accumulated = probs
            else:
                accumulated += probs
            print(f"  Pass {i + 1}/{len(all_tfms)}")

        final_probs = accumulated / len(all_tfms)
    else:
        print("Running standard inference (no TTA)...")
        ds = AnimeTestDataset(test_dir, transform=build_val_transforms(args.img_size))
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        all_ids, final_probs = run_inference(model, loader, device)

    # -- Save probabilities (for ensembling) ------------------------
    probs_path = out_dir / "test_probs.npy"
    np.save(str(probs_path), final_probs)
    ids_path = out_dir / "test_ids.json"
    with open(ids_path, "w") as f:
        json.dump(all_ids, f)
    print(f"Probs saved  -> {probs_path}")
    print(f"IDs saved    -> {ids_path}")

    # -- Write submission.csv ----------------------------------------
    df = probs_to_submission(
        all_ids, final_probs, id2label,
        output_path=str(out_dir / "submission.csv"),
    )

    # -- Confidence stats (debugging) -------------------------------
    top1_conf = final_probs.max(axis=1)
    print(f"\nConfidence stats:")
    print(f"  Mean top-1 confidence : {top1_conf.mean():.4f}")
    print(f"  Min top-1 confidence  : {top1_conf.min():.4f}")
    print(f"  % predictions < 0.5   : {(top1_conf < 0.5).mean() * 100:.1f}%")


def parse_args():
    p = argparse.ArgumentParser(description="TTA Inference for OTAKU AI DOJO")
    p.add_argument("--data_dir",    type=str, required=True)
    p.add_argument("--label_map",   type=str, default="eda_output/label_map.json")
    p.add_argument("--checkpoint",  type=str, required=True)
    p.add_argument("--model",       type=str, default="convnext_large")
    p.add_argument("--img_size",    type=int, default=384)
    p.add_argument("--tta_n",       type=int, default=5,
                   help="Number of TTA passes (1 = no TTA, max 5)")
    p.add_argument("--batch_size",  type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--output_dir",  type=str, default="runs/inference")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
