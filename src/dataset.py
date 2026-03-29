"""
Dataset & Augmentation - OTAKU AI DOJO
Style-invariant augmentation pipeline designed to bridge the 2-style -> 6-unknown-style gap.
"""
import json
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image


# ------------------------------------------------------------------------------
# Augmentation Pipelines
# ------------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def build_train_transforms(img_size: int = 384, rand_augment_n: int = 2, rand_augment_m: int = 9):
    """
    Heavy augmentation designed for style-invariant training.
    Key choices:
      - RandomGrayscale (p=0.2): eliminates color-style dependency
      - RandAugment: simulates shearing, posterizing, equalization
      - RandomErasing: forces reliance on structural (not texture) cues
    """
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandAugment(num_ops=rand_augment_n, magnitude=rand_augment_m),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_val_transforms(img_size: int = 384):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_tta_transforms(img_size: int = 384):
    """
    Returns a list of transforms for Test-Time Augmentation.
    Predictions are averaged across all TTA variants.
    """
    base = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return [
        # Original
        transforms.Compose(base),
        # Horizontal flip
        transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        # Slightly larger crop
        transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        # Flip + larger crop
        transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.CenterCrop(img_size),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        # Grayscale -> RGB (style-neutral)
        transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
    ]


# ------------------------------------------------------------------------------
# MixUp / CutMix
# ------------------------------------------------------------------------------

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    idx = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size, _, H, W = x.size()
    idx = torch.randperm(batch_size, device=x.device)

    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return mixed_x, y, y[idx], lam


def mixup_cutmix_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ------------------------------------------------------------------------------
# Dataset Classes
# ------------------------------------------------------------------------------

class AnimeTrainDataset(Dataset):
    """
    Expects train_dir organized as: train_dir/<label>/<image.jpg>
    or: train_dir/<label>/<style>/<image.jpg>
    """
    def __init__(
        self,
        train_dir: str,
        label_map_path: str,
        transform=None,
        indices: Optional[list] = None,
    ):
        self.transform = transform
        with open(label_map_path) as f:
            maps = json.load(f)
        self.label2id: dict = maps["label2id"]

        self.samples = []  # list of (path, label_id)
        train_dir = Path(train_dir)
        for label_dir in sorted(train_dir.iterdir()):
            if not label_dir.is_dir() or label_dir.name not in self.label2id:
                continue
            lid = self.label2id[label_dir.name]
            for p in label_dir.rglob("*.jpg"):
                self.samples.append((str(p), lid))
            for p in label_dir.rglob("*.png"):
                self.samples.append((str(p), lid))

        if indices is not None:
            self.samples = [self.samples[i] for i in indices]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def get_class_weights(self) -> torch.Tensor:
        """For WeightedRandomSampler - upsamples rare classes."""
        counts = {}
        for _, lid in self.samples:
            counts[lid] = counts.get(lid, 0) + 1
        n_classes = max(counts.keys()) + 1
        weights = torch.zeros(n_classes)
        for lid, cnt in counts.items():
            weights[lid] = 1.0 / cnt
        sample_weights = torch.tensor([weights[lid] for _, lid in self.samples])
        return sample_weights


class AnimeTestDataset(Dataset):
    def __init__(self, test_dir: str, transform=None):
        self.transform = transform
        test_dir = Path(test_dir)
        self.samples = []
        for p in sorted(test_dir.rglob("*.jpg")):
            self.samples.append((str(p), p.name))
        for p in sorted(test_dir.rglob("*.png")):
            self.samples.append((str(p), p.name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, img_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, img_id


# ------------------------------------------------------------------------------
# DataLoader Factories
# ------------------------------------------------------------------------------

def build_dataloaders(
    train_dir: str,
    label_map_path: str,
    img_size: int = 384,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.1,
    use_weighted_sampler: bool = True,
    rand_augment_n: int = 2,
    rand_augment_m: int = 9,
    seed: int = 42,
    distributed: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """Returns (train_loader, val_loader)."""
    # Build full dataset to get indices
    full_ds = AnimeTrainDataset(
        train_dir, label_map_path,
        transform=None,  # transforms applied after split
    )
    n = len(full_ds)
    rng = np.random.default_rng(seed)

    # Stratified split
    from sklearn.model_selection import StratifiedShuffleSplit
    labels = [s[1] for s in full_ds.samples]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(range(n), labels))

    train_ds = AnimeTrainDataset(
        train_dir, label_map_path,
        transform=build_train_transforms(img_size, rand_augment_n, rand_augment_m),
        indices=list(train_idx),
    )
    val_ds = AnimeTrainDataset(
        train_dir, label_map_path,
        transform=build_val_transforms(img_size),
        indices=list(val_idx),
    )

    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_ds, shuffle=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        )
    elif use_weighted_sampler:
        sample_weights = train_ds.get_class_weights()
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True,
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader


def build_test_loader(
    test_dir: str,
    img_size: int = 384,
    batch_size: int = 64,
    num_workers: int = 4,
) -> DataLoader:
    ds = AnimeTestDataset(test_dir, transform=build_val_transforms(img_size))
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)
