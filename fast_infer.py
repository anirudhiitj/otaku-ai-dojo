"""
Fast single-pass inference - no TTA, large batch, GPU 6.
Usage: CUDA_VISIBLE_DEVICES=6 python fast_infer.py
"""
import os, gc
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import timm

# -- CONFIG --------------------------------------------------------------------
CKPT_PATH   = "runs/eva02_large/best_model1.pth"
TEST_DIR    = "data/test"
LABEL_CSV   = "data/label_mapping.csv"
OUT_CSV     = "submission.csv"
IMG_SIZE    = 448
BATCH_SIZE  = 192
NUM_WORKERS = 8
NUM_CLASSES = 630
BACKBONE    = "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"
DROP_PATH   = 0.0   # no dropout at inference

DEVICE    = torch.device("cuda")
AMP_DTYPE = torch.bfloat16

# -- LABEL MAP -----------------------------------------------------------------
df       = pd.read_csv(LABEL_CSV)
id2label = {int(row[df.columns[0]]): str(row[df.columns[1]]) for _, row in df.iterrows()}

# -- DATASET -------------------------------------------------------------------
tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

class TestDS(Dataset):
    def __init__(self, test_dir, transform):
        self.transform = transform
        self.samples = sorted(
            [(str(p), p.name) for ext in ("*.jpg", "*.png", "*.jpeg")
             for p in Path(test_dir).glob(ext)]
        )
        print(f"  Test images: {len(self.samples):,}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, name = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), name

# -- MODEL ---------------------------------------------------------------------
class AnimeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE, pretrained=False, num_classes=0,
            img_size=IMG_SIZE, drop_path_rate=DROP_PATH,
        )
        self.head = nn.Linear(self.backbone.num_features, NUM_CLASSES)

    def forward(self, x):
        return self.head(self.backbone(x))

print("Loading model...")
model = AnimeClassifier()
state = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
sd    = state.get("model_state_dict", state)
sd    = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}

# Skip pos_embed and cls_token to handle size mismatch
sd_filtered = {k: v for k, v in sd.items() if k not in ["backbone.pos_embed", "backbone.cls_token"]}
model.load_state_dict(sd_filtered, strict=False)
print(f"  Loaded epoch {state.get('epoch')}  |  best F1 = {state.get('best_f1', '?'):.5f}")

model = model.to(DEVICE).eval()

# compile for extra speed on H200
try:
    model = torch.compile(model, mode="reduce-overhead")
    print("  torch.compile: ON")
except Exception as e:
    print(f"  torch.compile skipped: {e}")

# -- INFERENCE -----------------------------------------------------------------
loader = DataLoader(TestDS(TEST_DIR, tfm), batch_size=BATCH_SIZE,
                    shuffle=False, num_workers=NUM_WORKERS,
                    pin_memory=True, prefetch_factor=4)

all_preds, all_ids = [], []
with torch.no_grad():
    for imgs, img_ids in tqdm(loader, desc="Inferring"):
        imgs = imgs.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            logits = model(imgs)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_ids.extend(img_ids)

# -- SAVE ----------------------------------------------------------------------
sub = pd.DataFrame({"id": all_ids, "label_id": all_preds})
sub = sub.sort_values("id").reset_index(drop=True)
sub.to_csv(OUT_CSV, index=False)

print(f"\n{'='*50}")
print(f"  Saved  ->  {OUT_CSV}")
print(f"   Rows           : {len(sub):,}")
print(f"   Classes covered: {sub['label_id'].nunique()}")
print(sub.head(10).to_string())
