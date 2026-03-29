"""
Fast inference script for otaku-ai-dojo
Run: CUDA_VISIBLE_DEVICES=6 python inference_ready.py
"""
import os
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
import sys

# -- CONFIG
CKPT_PATH   = "runs/eva02_large/best_model1.pth"
TEST_DIR    = "data/test"
LABEL_CSV   = "data/label_mapping.csv"
OUT_CSV     = "submission.csv"
IMG_SIZE    = 448
BATCH_SIZE  = 192
NUM_WORKERS = 8
NUM_CLASSES = 630
BACKBONE    = "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"
DROP_PATH   = 0.0

DEVICE    = torch.device("cuda")
AMP_DTYPE = torch.bfloat16

# Check if model exists
if not Path(CKPT_PATH).exists():
    print(f"❌ Model not found at: {CKPT_PATH}")
    print(f"Please download best_model.pth from Kaggle and place it in: {CKPT_PATH}")
    sys.exit(1)

print(f"✅ Model found at: {CKPT_PATH}")

# -- LABEL MAP
try:
    df = pd.read_csv(LABEL_CSV)
    id2label = {int(row[df.columns[0]]): str(row[df.columns[1]]) for _, row in df.iterrows()}
    print(f"✅ Loaded {len(id2label)} labels from {LABEL_CSV}")
except Exception as e:
    print(f"⚠️  Label map error: {e}")
    id2label = {i: f"class_{i}" for i in range(NUM_CLASSES)}

# -- DATASET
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
             for p in Path(test_dir).rglob(ext)])
        print(f"   Found {len(self.samples)} test images")
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        path, fname = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), fname

# -- MODEL
print("\n🔄 Loading model...")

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

model = AnimeClassifier()
ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
state_dict = ckpt.get("model_state_dict", ckpt)

# Remove various module prefixes
state_dict = {k.replace("module.", "").replace("_orig_mod.", "").replace("backbone.", ""): v 
              for k, v in state_dict.items()}

model.load_state_dict(state_dict, strict=False)
model = model.to(DEVICE)
model.eval()

# Try torch.compile for speed
try:
    model = torch.compile(model, mode="reduce-overhead")
    print(f"   ✅ torch.compile: ON")
except Exception as e:
    print(f"   ℹ️  torch.compile skipped: {e}")

print(f"✅ Model loaded: {BACKBONE}")

# -- INFERENCE
print(f"\n🔊 Running inference on {TEST_DIR}...")
ds = TestDS(TEST_DIR, tfm)
dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

predictions = []

with torch.no_grad():
    for batch, fnames in tqdm(dl, desc="Inferencing"):
        batch = batch.to(DEVICE)
        
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            logits = model(batch)
        
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        
        for fname, pred in zip(fnames, preds):
            predictions.append({
                "id": fname.replace(".jpg", "").replace(".png", "").replace(".jpeg", ""),
                "target": id2label.get(int(pred), f"class_{pred}")
            })

# -- SAVE RESULTS
df_out = pd.DataFrame(predictions)
df_out.to_csv(OUT_CSV, index=False)
print(f"\n✅ Results saved to: {OUT_CSV}")
print(f"\nFirst 5 predictions:")
print(df_out.head())
