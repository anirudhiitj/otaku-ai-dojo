"""
Multi-Model Ensemble + Final Submission - OTAKU AI DOJO
Loads pre-computed probability arrays from multiple models and combines them.

Usage:
  # After running inference.py for each model:
  python src/ensemble.py \
      --probs_dirs runs/convnext_large runs/vit_large \
      --label_map eda_output/label_map.json \
      --output_dir runs/ensemble \
      --weights 0.55 0.45          # optional, defaults to uniform average
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax


def load_model_outputs(probs_dir: str) -> tuple[list[str], np.ndarray]:
    """Load image IDs and probability array saved by inference.py."""
    d = Path(probs_dir)
    ids_path   = d / "test_ids.json"
    probs_path = d / "test_probs.npy"
    if not ids_path.exists() or not probs_path.exists():
        raise FileNotFoundError(
            f"Expected test_ids.json and test_probs.npy in {d}.\n"
            f"Run inference.py first."
        )
    with open(ids_path) as f:
        ids = json.load(f)
    probs = np.load(str(probs_path))  # shape [N, num_classes]
    return ids, probs


def ensemble_probs(
    probs_list: list[np.ndarray],
    weights: list[float] = None,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Weighted average of softmax probability arrays.
    Optionally apply temperature scaling before averaging.
    """
    if weights is None:
        weights = [1.0 / len(probs_list)] * len(probs_list)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    combined = np.zeros_like(probs_list[0])
    for w, probs in zip(weights, probs_list):
        if temperature != 1.0:
            # Temperature scaling: sharpen (T<1) or soften (T>1) predictions
            logits_approx = np.log(np.clip(probs, 1e-10, 1.0))
            probs = softmax(logits_approx / temperature, axis=1)
        combined += w * probs
    return combined


def probs_to_submission(
    image_ids: list[str],
    probs: np.ndarray,
    id2label: dict,
    output_path: str,
) -> pd.DataFrame:
    pred_indices = probs.argmax(axis=1)
    label_ids = [id2label.get(str(idx), id2label.get(idx, idx)) for idx in pred_indices]
    df = pd.DataFrame({"id": image_ids, "label_id": label_ids})
    df.to_csv(output_path, index=False)
    print(f"Submission saved -> {output_path}  ({len(df)} rows)")
    return df


def confidence_report(probs: np.ndarray, label: str = "Ensemble"):
    top1 = probs.max(axis=1)
    top2 = np.partition(probs, -2, axis=1)[:, -2]
    margin = top1 - top2
    print(f"\n{label} confidence report:")
    print(f"  Mean top-1 conf  : {top1.mean():.4f}")
    print(f"  Median top-1 conf: {np.median(top1):.4f}")
    print(f"  Min top-1 conf   : {top1.min():.4f}")
    print(f"  Mean margin      : {margin.mean():.4f}  (top1 - top2)")
    print(f"  % predictions < 0.5: {(top1 < 0.5).mean() * 100:.1f}%")


def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- Load label map ---------------------------------------------
    with open(args.label_map) as f:
        maps = json.load(f)
    id2label = maps["id2label"]

    # -- Load each model's probability array ------------------------
    all_ids_list = []
    all_probs_list = []
    print(f"Loading {len(args.probs_dirs)} model outputs...")
    for d in args.probs_dirs:
        ids, probs = load_model_outputs(d)
        all_ids_list.append(ids)
        all_probs_list.append(probs)
        print(f"  {d}: shape={probs.shape}, max_conf={probs.max(axis=1).mean():.4f}")

    # Verify all models have the same test IDs in same order
    reference_ids = all_ids_list[0]
    for i, ids in enumerate(all_ids_list[1:], 1):
        assert ids == reference_ids, (
            f"Model {i} has different test IDs than model 0. "
            "Ensure all inference runs used the same test directory."
        )

    # -- Parse weights ----------------------------------------------
    weights = args.weights if args.weights else None
    if weights and len(weights) != len(all_probs_list):
        raise ValueError(f"--weights has {len(weights)} values but {len(all_probs_list)} models given")

    # -- Ensemble ---------------------------------------------------
    print(f"\nEnsembling {len(all_probs_list)} models "
          f"(weights={weights or 'uniform'}, temperature={args.temperature})...")
    ensemble = ensemble_probs(all_probs_list, weights=weights, temperature=args.temperature)

    confidence_report(ensemble, label="Ensemble")

    # Also print single-model confidence for comparison
    for i, (probs, d) in enumerate(zip(all_probs_list, args.probs_dirs)):
        confidence_report(probs, label=f"Model {i} ({Path(d).name})")

    # -- Save ensemble probs ----------------------------------------
    np.save(str(out_dir / "ensemble_probs.npy"), ensemble)
    with open(out_dir / "ensemble_ids.json", "w") as f:
        json.dump(reference_ids, f)

    # -- Write submission.csv ---------------------------------------
    probs_to_submission(
        reference_ids, ensemble, id2label,
        output_path=str(out_dir / "submission.csv"),
    )

    # -- Also generate per-model submissions for reference ----------
    for i, (probs, d) in enumerate(zip(all_probs_list, args.probs_dirs)):
        name = Path(d).name
        probs_to_submission(
            reference_ids, probs, id2label,
            output_path=str(out_dir / f"submission_{name}.csv"),
        )

    print(f"\nAll submissions written to {out_dir}/")
    print("Select up to 2 final submissions on Kaggle:")
    print(f"  1. {out_dir / 'submission.csv'}  <- ensemble (primary)")
    print(f"  2. {out_dir / f'submission_{Path(args.probs_dirs[0]).name}.csv'}  <- best single model")


def parse_args():
    p = argparse.ArgumentParser(description="Ensemble inference for OTAKU AI DOJO")
    p.add_argument("--probs_dirs",  type=str, nargs="+", required=True,
                   help="Directories containing test_probs.npy and test_ids.json")
    p.add_argument("--label_map",   type=str, default="eda_output/label_map.json")
    p.add_argument("--output_dir",  type=str, default="runs/ensemble")
    p.add_argument("--weights",     type=float, nargs="*", default=None,
                   help="Per-model weights (unnormalized). Defaults to uniform.")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Temperature scaling (1.0 = off). >1 softens, <1 sharpens.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
