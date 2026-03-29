# OTAKU AI DOJO - H200 143 GB Implementation Plan

## Competition Summary
| Property | Detail |
|---|---|
| Task | Multi-class image classification (630 classes) |
| Train styles | 2 known styles |
| Test styles | 6 **unknown** styles |
| Metric | **Macro F1** |
| Time limit | 24 hours |
| Submissions/day | 20; max 2 final selections |
| External data |   |
| Pretrained models |   |

---

## Hardware: H200 SXM5 - 141 GB HBM3e
Key unlocks vs a T4/V100:
- **Batch size 96-256** at high resolution -> stable gradients, faster convergence
- **bfloat16** (native on H200) -> no precision loss vs fp16, no overflow risk
- **torch.compile(mode="max-autotune")** -> fuses kernels, saves ~25% time
- **Flash-Attention 2** built into timm ViT/EVA02 -> nearly free memory for transformers
- Can train **two 300M-param models** sequentially and still have hours to spare

---

## Model Choice - Why EVA02-Large + ConvNeXt-XXLarge

| Model | Params | Pretrain | img_size | batch | Est. epoch |
|---|---|---|---|---|---|
| **EVA02-Large** | 307M | MIM + IN22k + IN1k | 448 | 96 | ~7 min |
| **ConvNeXt-XXLarge** | 846M | CLIP LAION-2B + IN22k | 384 | 128 | ~8 min |
| ViT-Huge (backup) | 632M | LAION2B CLIP | 336 | 96 | ~9 min |

**Why these two together:**
- EVA02 = transformer, global attention -> style-invariant semantics
- ConvNeXt-XXL = CNN with CLIP-aligned features -> different error modes
- Ensemble of orthogonal models is always stronger than two similar ones

---

## 24-Hour Timeline on H200

| Clock | Phase | Command |
|---|---|---|
| 00:00 | Setup venv + download | `bash setup_venv.sh && bash run.sh` (runs everything) |
| 00:30 | EDA (auto in run.sh) | - |
| 00:45 | Train EVA02-Large (60 ep) | auto - ~7 h |
| 07:45 | Train ConvNeXt-XXLarge (50 ep) | auto - ~7 h |
| 15:00 | TTA inference x 5 | auto - ~20 min |
| 15:20 | Ensemble -> submission.csv | auto - ~5 min |
| 15:30 | Submit #1 ensemble, #2 EVA02 | manual `kaggle` commands printed at end |
| 15:30-24:00 | Optional: 3rd model (ViT-Huge) | run `extra_model.sh` |

---

## Training Hyperparameters

### EVA02-Large
```
img_size      : 448
batch_size    : 96           (~ 55 GB VRAM with bf16)
epochs        : 60
lr (head)     : 5e-4
lr (backbone) : 5e-5  (10x smaller)
weight_decay  : 1e-2
warmup        : 5 epochs linear  (1e-7 -> 5e-4)
scheduler     : CosineAnnealing -> eta_min=1e-7
mixup_alpha   : 0.4
cutmix_alpha  : 1.0  (50% chance each batch)
label_smoothing: 0.1
rand_augment  : n=2, m=9
drop_path     : 0.3
torch.compile : max-autotune
```

### ConvNeXt-XXLarge
```
img_size      : 384
batch_size    : 128          (~ 70 GB VRAM with bf16)
epochs        : 50
lr (head)     : 3e-4
lr (backbone) : 3e-5
seed          : 123          (different seed = independent model)
(rest same as EVA02)
```

---

## Style-Invariant Augmentation Pipeline
```
Resize(img_size + 32) -> RandomCrop(img_size)
RandomHorizontalFlip(0.5)
ColorJitter(0.4, 0.4, 0.4, 0.1)     <- destabilise colour palette
RandomGrayscale(0.2)                  <- CRITICAL: kills colour-style dependency
RandAugment(n=2, m=9)                 <- shear / posterize / equalize / invert
ToTensor()
RandomErasing(0.3)                    <- forces structural reliance
Normalize (ImageNet mean/std)
+
MixUp(a=0.4) / CutMix(a=1.0)        <- applied per-batch at 50% probability
```

---

## TTA Strategy (5 passes per image)
1. Original 
2. Horizontal flip
3. Slightly larger resize + centre crop
4. Flip + larger crop
5. Grayscale -> 3-channel (test-time style neutralisation)

Final prediction = mean of 5 softmax vectors.

---

## Ensemble Weights
```
EVA02-Large     0.55   (ViT attention -> less style bias)
ConvNeXt-XXL    0.45   (CNN+CLIP -> complementary errors)
```
Weighted softmax average -> argmax -> label_id.

---

## 2 Final Submission Selections
| Slot | File | Description |
|---|---|---|
| #1 | `runs/ensemble/submission.csv` | EVA02+ConvNeXt-XXL ensemble, TTAx5 |
| #2 | `runs/eva02_large/submission.csv` | EVA02-Large single model, TTAx5 |

---

## File Structure
```
otaku-ai-dojo/
|-- PLAN.md
|-- setup_venv.sh       <- STEP 1: create venv + install + sanity check
|-- run.sh              <- STEP 2: full pipeline (download -> train -> infer -> ensemble)
|-- src/
|   |-- eda.py
|   |-- dataset.py      <- style-invariant augmentation, MixUp/CutMix
|   |-- model.py        <- EVA02 / ConvNeXt-XXL / ViT-H / Swin-V2-G via timm
|   |-- losses.py       <- LabelSmoothing, Focal, ArcFace
|   |-- train.py        <- H200 training loop + Rich live monitor
|   |-- inference.py    <- TTA inference -> test_probs.npy
|   \-- ensemble.py     <- weighted softmax ensemble -> submission.csv
\-- configs/            <- YAML configs for reference
```


## Competition Summary
| Property | Detail |
|---|---|
| Task | Multi-class image classification (630 classes) |
| Train styles | 2 known styles |
| Test styles | 6 **unknown** styles |
| Metric | **Macro F1** |
| Time limit | 24 hours |
| Submissions/day | 20 |
| External data |  Not allowed |
| Pretrained models |  Allowed |

---

## Core Challenge: Style Shift
The critical problem is **domain shift** - models trained on 2 styles must generalize to 6 unseen styles.
The strategy is _style-invariant feature learning_ via:
1. **Aggressive augmentation** to simulate unseen rendering styles
2. **Powerful ImageNet pretrained backbones** (semantic structure > style texture)
3. **ArcFace-style loss** for tight inter-class discrimination across all 630 classes
4. **TTA at inference** to smooth over style artifacts

---

## Directory Structure
```
otaku-ai-dojo/
|-- PLAN.md               <- this file
|-- setup.py              <- install dependencies
|-- src/
|   |-- eda.py            <- exploratory data analysis
|   |-- dataset.py        <- Dataset class + augmentation pipelines
|   |-- model.py          <- model architectures (ViT, ConvNeXt, EfficientNet)
|   |-- losses.py         <- ArcFace, Focal, LabelSmoothing losses
|   |-- train.py          <- training loop with cosine LR + mixed precision
|   |-- inference.py      <- TTA inference + CSV generation
|   \-- ensemble.py       <- multi-model ensemble + final submission
|-- configs/
|   |-- convnext_large.yaml
|   |-- vit_large.yaml
|   \-- efficientnet_v2.yaml
\-- notebooks/
    \-- quickstart.ipynb  <- end-to-end Kaggle notebook
```

---

## Phase-by-Phase Plan (24 hours)

### Phase 1 - Setup & EDA (Hour 0-1)
- [ ] Run `kaggle competitions download otaku-ai-dojo`
- [ ] Inspect directory structure (train/test split, image sizes, class distribution)
- [ ] Count images per class -> check imbalance
- [ ] Visualize sample images across both training styles
- [ ] Confirm image size range -> decide input resolution

### Phase 2 - Baseline (Hour 1-4)
- [ ] EfficientNetV2-S with ImageNet weights, `img_size=224`
- [ ] Light augmentation: RandomHFlip + Normalize
- [ ] 10 epochs, AdamW, CosineAnnealingLR
- [ ] Quick validation split (stratified 10%)
- [ ] Generate first submission -> establish baseline F1

### Phase 3 - Style-Invariant Training (Hour 4-12)
**Model upgrade:** ConvNeXt-Large or ViT-Large (EVA02)
**Key augmentations for style shift:**
```
RandAugment (n=2, m=9)
RandomHorizontalFlip
ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
RandomGrayscale(p=0.2)       <- kills color-style bias
RandomErasing(p=0.3)
MixUp(alpha=0.4)
CutMix(alpha=1.0)
Normalize (ImageNet stats)
```
**Training:**
- Input size: 384x384 (better for fine-grained anime features)
- Loss: ArcFace (s=64, m=0.5) or LabelSmoothing CE (e=0.1)
- Optimizer: AdamW (lr=3e-4, weight_decay=1e-2)
- Scheduler: Cosine with 5-epoch warmup
- Mixed precision (fp16)
- Gradient clipping (max_norm=1.0)
- 30-50 epochs

### Phase 4 - TTA & Second Model (Hour 12-18)
- [ ] Enable TTA: 5-10 augmented passes per test image, average softmax logits
- [ ] Train second backbone (e.g., EfficientNetV2-L or Swin-L) with same config
- [ ] Validate ensemble improves macro F1 vs single model

### Phase 5 - Ensemble & Final Submission (Hour 18-22)
- [ ] Softmax ensemble of best 2-3 models (weighted average)
- [ ] Optionally apply temperature scaling on logits
- [ ] Use argmax -> map to label_id -> write submission.csv
- [ ] Select 2 final submissions: (1) best single model, (2) ensemble

### Phase 6 - Buffer (Hour 22-24)
- [ ] Reserve for debugging bad predictions or rerunning inference

---

## Model Selection

| Model | Params | Why |
|---|---|---|
| **ConvNeXt-Large** | 197M | Best accuracy/speed tradeoff; strong texture-free features |
| **ViT-Large/16 (EVA02)** | 307M | Transformer global attention; less style-biased |
| **EfficientNetV2-L** | 120M | Fast baseline; good for quick iteration |
| **Swin-L** | 197M | Hierarchical ViT; strong on fine-grained tasks |

**Primary**: ConvNeXt-Large + ViT-Large ensemble  
**Fallback**: EfficientNetV2-L if GPU memory constrained

---

## Loss Function Strategy
```
Primary:   CrossEntropyLoss(label_smoothing=0.1)
Secondary: ArcFace (s=64, m=0.3, easy_margin=False)
```
ArcFace enforces angular margins between all 630 classes -> better discrimination  
Label smoothing prevents overfit to training styles

---

## Macro F1 Optimization
Since metric is **macro F1** (all classes weighted equally):
- Oversample rare classes or use class-weighted sampler
- Monitor per-class F1 during validation
- Post-process: for low-confidence predictions, consider nearest-neighbor search in embedding space

---

## Config Files

### `configs/convnext_large.yaml`
```yaml
model:
  backbone: convnext_large
  pretrained: true
  img_size: 384
  num_classes: 630
  drop_path_rate: 0.2

train:
  epochs: 40
  batch_size: 32
  optimizer: adamw
  lr: 3e-4
  weight_decay: 1e-2
  warmup_epochs: 5
  scheduler: cosine
  mixup_alpha: 0.4
  cutmix_alpha: 1.0
  label_smoothing: 0.1
  fp16: true

augmentation:
  rand_augment: true
  rand_augment_n: 2
  rand_augment_m: 9
  random_grayscale_p: 0.2
  random_erasing_p: 0.3
  hflip_p: 0.5

inference:
  tta_n: 7
  batch_size: 64
```

---

## Submission Strategy
| Submission | Description |
|---|---|
| #1 | Best single-model (ConvNeXt-L, 384px, TTAx7) |
| #2 | Ensemble of ConvNeXt-L + ViT-L (softmax avg, TTAx7) |

-> Select both as final submissions (covers separate bets)

---

## Risk Mitigation
| Risk | Mitigation |
|---|---|
| Catastrophic style shift | RandomGrayscale + heavy ColorJitter |
| Class confusion (630 classes) | ArcFace margin loss |
| Overfitting to 2 train styles | MixUp/CutMix + RandAugment |
| GPU OOM | Gradient checkpointing, smaller batch |
| Low macro F1 for rare classes | Weighted sampler or oversampling |
