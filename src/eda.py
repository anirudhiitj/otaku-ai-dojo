"""
EDA Script - OTAKU AI DOJO
Analyzes dataset structure, class distribution, and image properties.
Run: python src/eda.py --data_dir /path/to/competition/data
"""
import os
import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True, help="Root competition data directory")
    p.add_argument("--out_dir", type=str, default="eda_output")
    p.add_argument("--n_samples", type=int, default=16, help="Grid sample images to visualize")
    return p.parse_args()


def walk_dataset(train_dir: Path) -> pd.DataFrame:
    """Return DataFrame with columns: path, label, style, filename."""
    records = []
    for label_dir in sorted(train_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for img_path in label_dir.rglob("*.jpg"):
            # Infer style from subdirectory depth if structured, else flat
            parts = img_path.relative_to(label_dir).parts
            style = parts[0] if len(parts) > 1 else "default"
            records.append({
                "path": str(img_path),
                "label": label,
                "style": style,
                "filename": img_path.name,
            })
        for img_path in label_dir.rglob("*.png"):
            parts = img_path.relative_to(label_dir).parts
            style = parts[0] if len(parts) > 1 else "default"
            records.append({
                "path": str(img_path),
                "label": label,
                "style": style,
                "filename": img_path.name,
            })
    return pd.DataFrame(records)


def analyze_image_sizes(df: pd.DataFrame, sample_n: int = 500) -> dict:
    """Sample image sizes to understand resolution distribution."""
    sample = df.sample(min(sample_n, len(df)), random_state=42)
    widths, heights = [], []
    for path in tqdm(sample["path"], desc="Sampling image sizes"):
        try:
            with Image.open(path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception:
            pass
    return {
        "width_mean": float(np.mean(widths)),
        "height_mean": float(np.mean(heights)),
        "width_min": int(np.min(widths)),
        "height_min": int(np.min(heights)),
        "width_max": int(np.max(widths)),
        "height_max": int(np.max(heights)),
        "width_median": float(np.median(widths)),
        "height_median": float(np.median(heights)),
    }


def plot_class_distribution(df: pd.DataFrame, out_dir: Path):
    counts = df["label"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    axes[0].bar(range(len(counts)), counts.values, color="steelblue", alpha=0.8)
    axes[0].set_title(f"Images per class (n={len(counts)} classes)")
    axes[0].set_xlabel("Class index (sorted by count)")
    axes[0].set_ylabel("Number of images")
    axes[0].axhline(counts.mean(), color="red", linestyle="--", label=f"Mean={counts.mean():.0f}")
    axes[0].legend()

    axes[1].hist(counts.values, bins=30, color="darkorange", alpha=0.8, edgecolor="black")
    axes[1].set_title("Distribution of images per class")
    axes[1].set_xlabel("Images per class")
    axes[1].set_ylabel("Number of classes")

    plt.tight_layout()
    path = out_dir / "class_distribution.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved -> {path}")


def plot_sample_grid(df: pd.DataFrame, out_dir: Path, n: int = 16):
    sample = df.sample(n, random_state=0)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()
    for ax, (_, row) in zip(axes, sample.iterrows()):
        try:
            img = Image.open(row["path"]).convert("RGB")
            ax.imshow(img)
        except Exception:
            ax.text(0.5, 0.5, "error", ha="center", va="center")
        ax.set_title(f"{row['label'][:15]}\n{row['style']}", fontsize=7)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    plt.suptitle("Sample training images", fontsize=12)
    plt.tight_layout()
    path = out_dir / "sample_grid.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved -> {path}")


def analyze_test_set(test_dir: Path) -> pd.DataFrame:
    records = []
    for img_path in test_dir.rglob("*.jpg"):
        records.append({"path": str(img_path), "id": img_path.name})
    for img_path in test_dir.rglob("*.png"):
        records.append({"path": str(img_path), "id": img_path.name})
    return pd.DataFrame(records)


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    print("=" * 60)
    print("OTAKU AI DOJO - EDA")
    print("=" * 60)

    # -- Training set ----------------------------------------------
    print("\n[1/5] Walking training directory...")
    df_train = walk_dataset(train_dir)
    print(f"  Total training images : {len(df_train):,}")
    print(f"  Unique classes        : {df_train['label'].nunique()}")
    print(f"  Detected styles       : {sorted(df_train['style'].unique())}")

    # Class balance stats
    counts = df_train["label"].value_counts()
    print(f"\n  Images per class:")
    print(f"    min  = {counts.min()}")
    print(f"    max  = {counts.max()}")
    print(f"    mean = {counts.mean():.1f}")
    print(f"    std  = {counts.std():.1f}")

    # -- Style breakdown -------------------------------------------
    print("\n[2/5] Style breakdown:")
    style_counts = df_train["style"].value_counts()
    print(style_counts.to_string())

    # -- Image sizes -----------------------------------------------
    print("\n[3/5] Sampling image sizes (500 images)...")
    size_stats = analyze_image_sizes(df_train)
    print(f"  Width  : mean={size_stats['width_mean']:.0f} "
          f"min={size_stats['width_min']} max={size_stats['width_max']}")
    print(f"  Height : mean={size_stats['height_mean']:.0f} "
          f"min={size_stats['height_min']} max={size_stats['height_max']}")
    if size_stats["width_median"] >= 300:
        rec_size = 384
    else:
        rec_size = 224
    print(f"  -> Recommended input size: {rec_size}x{rec_size}")

    # -- Test set --------------------------------------------------
    print("\n[4/5] Test set:")
    df_test = analyze_test_set(test_dir)
    print(f"  Total test images: {len(df_test):,}")

    # -- Visualizations --------------------------------------------
    print("\n[5/5] Generating plots...")
    plot_class_distribution(df_train, out_dir)
    plot_sample_grid(df_train, out_dir, n=args.n_samples)

    # -- Label mapping ---------------------------------------------
    unique_labels = sorted(df_train["label"].unique())
    label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    with open(out_dir / "label_map.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)
    print(f"\nLabel map saved -> {out_dir / 'label_map.json'}")

    # -- Summary ---------------------------------------------------
    summary = {
        "n_train": len(df_train),
        "n_test": len(df_test),
        "n_classes": int(df_train["label"].nunique()),
        "styles": sorted(df_train["style"].unique().tolist()),
        "images_per_class_min": int(counts.min()),
        "images_per_class_max": int(counts.max()),
        "images_per_class_mean": float(counts.mean()),
        "recommended_img_size": rec_size,
        **size_stats,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved -> {out_dir / 'summary.json'}")
    print("\nEDA complete v")


if __name__ == "__main__":
    main()
