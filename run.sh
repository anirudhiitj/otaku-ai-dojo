#!/usr/bin/env bash
# =============================================================================
#  OTAKU AI DOJO - Full Pipeline for H200 143 GB
#  Usage:  bash run.sh
#  All training is done inside a Python venv.
#  Logs to logs/<model>/train.log  with full epoch/loss/F1/VRAM telemetry.
# =============================================================================
set -euo pipefail

# -----------------------------------------------------------------------------
# 0. CONFIGURATION - edit these before running
# -----------------------------------------------------------------------------
COMPETITION="otaku-ai-dojo"           # Kaggle competition slug
DATA_DIR="./data"                     # where to unzip the dataset
VENV_DIR="./rl4vlm3"
LOG_DIR="./logs"
EDA_DIR="./eda_output"
RUNS_DIR="./runs"

# Kaggle credentials (set via env vars OR edit ~/.kaggle/kaggle.json)
# export KAGGLE_USERNAME="your_username"
# export KAGGLE_KEY="your_api_key"

# -----------------------------------------------------------------------------
# 1. CREATE VENV & INSTALL DEPS
# -----------------------------------------------------------------------------
echo "========================================"
echo "  [1/7] Creating Python venv"
echo "========================================"

python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet

echo "  Installing PyTorch (CUDA 12.1)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --quiet

echo "  Installing other dependencies..."
pip install \
    timm>=0.9.16 \
    scikit-learn>=1.4.0 \
    scipy>=1.12.0 \
    numpy>=1.26.0 \
    pandas>=2.2.0 \
    Pillow>=10.2.0 \
    tqdm>=4.66.0 \
    matplotlib>=3.8.0 \
    rich>=13.7.0 \
    kaggle>=1.6.3 \
    --quiet

echo "   Environment ready"
python -c "import torch; print(f'  PyTorch {torch.__version__}  CUDA {torch.version.cuda}  GPU: {torch.cuda.get_device_name(0)}')"

# -----------------------------------------------------------------------------
# 2. DOWNLOAD DATASET
# -----------------------------------------------------------------------------
echo ""
echo "========================================"
echo "  [2/7] Downloading dataset"
echo "========================================"

mkdir -p "$DATA_DIR"
if [ ! -d "$DATA_DIR/train" ]; then
    kaggle competitions download -c "$COMPETITION" -p "$DATA_DIR"
    echo "  Unzipping..."
    unzip -q "$DATA_DIR/${COMPETITION}.zip" -d "$DATA_DIR"
    echo "   Dataset ready at $DATA_DIR"
else
    echo "   Dataset already present, skipping download"
fi

# -----------------------------------------------------------------------------
# 3. EDA & LABEL MAP
# -----------------------------------------------------------------------------
echo ""
echo "========================================"
echo "  [3/7] EDA"
echo "========================================"

mkdir -p "$EDA_DIR" "$LOG_DIR"
python src/eda.py \
    --data_dir "$DATA_DIR" \
    --out_dir  "$EDA_DIR"  \
    --n_samples 32         \
    2>&1 | tee "$LOG_DIR/eda.log"

LABEL_MAP="$EDA_DIR/label_map.json"
echo "   Label map: $LABEL_MAP"

# -----------------------------------------------------------------------------
# 4. TRAIN MODEL 1 - EVA02-Large (448px, bs=96, 60 epochs)
#    Expected: ~6-8 h on H200;  macro F1 ~ 0.93+
# -----------------------------------------------------------------------------
echo ""
echo "========================================"
echo "  [4/7] Training EVA02-Large"
echo "========================================"

mkdir -p "$LOG_DIR/eva02_large"
python src/train.py \
    --data_dir      "$DATA_DIR"               \
    --label_map     "$LABEL_MAP"              \
    --model         eva02_large               \
    --img_size      448                       \
    --epochs        60                        \
    --batch_size    96                        \
    --lr            5e-4                      \
    --backbone_lr_scale 0.1                   \
    --weight_decay  1e-2                      \
    --warmup_epochs 5                         \
    --mixup_alpha   0.4                       \
    --cutmix_alpha  1.0                       \
    --label_smoothing 0.1                     \
    --loss          label_smoothing           \
    --val_split     0.1                       \
    --weighted_sampler                        \
    --rand_augment_n 2                        \
    --rand_augment_m 9                        \
    --patience      12                        \
    --num_workers   16                        \
    --drop_path_rate 0.3                      \
    --compile                                 \
    --output_dir    "$RUNS_DIR/eva02_large"   \
    2>&1 | tee "$LOG_DIR/eva02_large/train.log"

echo "   EVA02-Large done"

# -----------------------------------------------------------------------------
# 5. TRAIN MODEL 2 - ConvNeXt-XXLarge (384px, bs=128, 50 epochs)
#    CLIP LAION-2B pretrain - very different feature space, great for ensemble
#    Expected: ~5-7 h on H200;  macro F1 ~ 0.92+
# -----------------------------------------------------------------------------
echo ""
echo "========================================"
echo "  [5/7] Training ConvNeXt-XXLarge"
echo "========================================"

mkdir -p "$LOG_DIR/convnext_xxlarge"
python src/train.py \
    --data_dir      "$DATA_DIR"                   \
    --label_map     "$LABEL_MAP"                  \
    --model         convnext_xxlarge              \
    --img_size      384                           \
    --epochs        50                            \
    --batch_size    128                           \
    --lr            3e-4                          \
    --backbone_lr_scale 0.1                       \
    --weight_decay  1e-2                          \
    --warmup_epochs 5                             \
    --mixup_alpha   0.4                           \
    --cutmix_alpha  1.0                           \
    --label_smoothing 0.1                         \
    --loss          label_smoothing               \
    --val_split     0.1                           \
    --weighted_sampler                            \
    --rand_augment_n 2                            \
    --rand_augment_m 9                            \
    --patience      10                            \
    --num_workers   16                            \
    --drop_path_rate 0.3                          \
    --compile                                     \
    --seed          123                           \
    --output_dir    "$RUNS_DIR/convnext_xxlarge"  \
    2>&1 | tee "$LOG_DIR/convnext_xxlarge/train.log"

echo "   ConvNeXt-XXLarge done"

# -----------------------------------------------------------------------------
# 6. TTA INFERENCE - both models -> test_probs.npy
# -----------------------------------------------------------------------------
echo ""
echo "========================================"
echo "  [6/7] TTA Inference"
echo "========================================"

# EVA02-Large inference
python src/inference.py \
    --data_dir      "$DATA_DIR"                         \
    --label_map     "$LABEL_MAP"                        \
    --checkpoint    "$RUNS_DIR/eva02_large/best_model.pth" \
    --model         eva02_large                         \
    --img_size      448                                 \
    --tta_n         5                                   \
    --batch_size    64                                  \
    --num_workers   16                                  \
    --output_dir    "$RUNS_DIR/eva02_large"             \
    2>&1 | tee "$LOG_DIR/eva02_large/inference.log"

# ConvNeXt-XXLarge inference
python src/inference.py \
    --data_dir      "$DATA_DIR"                               \
    --label_map     "$LABEL_MAP"                              \
    --checkpoint    "$RUNS_DIR/convnext_xxlarge/best_model.pth" \
    --model         convnext_xxlarge                          \
    --img_size      384                                       \
    --tta_n         5                                         \
    --batch_size    96                                        \
    --num_workers   16                                        \
    --output_dir    "$RUNS_DIR/convnext_xxlarge"              \
    2>&1 | tee "$LOG_DIR/convnext_xxlarge/inference.log"

# -----------------------------------------------------------------------------
# 7. ENSEMBLE -> submission.csv
#    EVA02 weight 0.55, ConvNeXt-XXL weight 0.45
#    (EVA02 slightly higher weight as ViT features generalise better to unseen styles)
# -----------------------------------------------------------------------------
echo ""
echo "========================================"
echo "  [7/7] Ensemble + Final Submission"
echo "========================================"

python src/ensemble.py \
    --probs_dirs  "$RUNS_DIR/eva02_large" "$RUNS_DIR/convnext_xxlarge" \
    --label_map   "$LABEL_MAP"                                          \
    --weights     0.55 0.45                                             \
    --output_dir  "$RUNS_DIR/ensemble"                                  \
    2>&1 | tee "$LOG_DIR/ensemble.log"

# -----------------------------------------------------------------------------
# DONE
# -----------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  Pipeline complete!"
echo ""
echo "  Final submissions:"
echo "    #1 (ensemble)      -> $RUNS_DIR/ensemble/submission.csv"
echo "    #2 (best single)   -> $RUNS_DIR/eva02_large/submission.csv"
echo ""
echo "  Submit to Kaggle:"
echo "    kaggle competitions submit -c $COMPETITION \\"
echo "      -f $RUNS_DIR/ensemble/submission.csv -m 'EVA02+ConvNeXtXXL ensemble'"
echo "    kaggle competitions submit -c $COMPETITION \\"
echo "      -f $RUNS_DIR/eva02_large/submission.csv -m 'EVA02-Large TTA5'"
echo "============================================================"
