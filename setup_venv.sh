#!/usr/bin/env bash
# =============================================================================
#  setup_venv.sh  -  one-time environment setup only (no training)
#  Run this first to verify GPU + install everything before bash run.sh
# =============================================================================
set -euo pipefail

VENV_DIR="./rl4vlm3"

echo "Creating venv..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet

echo "Installing PyTorch (CUDA 12.1)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo "Installing other packages..."
pip install \
    "timm>=0.9.16" \
    "scikit-learn>=1.4.0" \
    "scipy>=1.12.0" \
    "numpy>=1.26.0" \
    "pandas>=2.2.0" \
    "Pillow>=10.2.0" \
    "tqdm>=4.66.0" \
    "matplotlib>=3.8.0" \
    "rich>=13.7.0" \
    "kaggle>=1.6.3"

echo ""
echo "==== System Check ===="
python - <<'EOF'
import torch, timm, sys
print(f"Python        : {sys.version.split()[0]}")
print(f"PyTorch       : {torch.__version__}")
print(f"CUDA          : {torch.version.cuda}")
print(f"GPU available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU name      : {p.name}")
    print(f"VRAM          : {p.total_memory / 1e9:.1f} GB")
    print(f"CUDA caps     : {p.major}.{p.minor}")
print(f"timm          : {timm.__version__}")

# Quick forward pass
model = timm.create_model("convnext_tiny", pretrained=False, num_classes=10)
x = torch.randn(2, 3, 224, 224)
y = model(x)
print(f"Sanity check  : output shape {tuple(y.shape)}  ")
EOF

echo ""
echo " Setup complete. Now set your Kaggle credentials:"
echo "  mkdir -p ~/.kaggle"
echo "  echo '{\"username\":\"YOUR_USER\",\"key\":\"YOUR_KEY\"}' > ~/.kaggle/kaggle.json"
echo "  chmod 600 ~/.kaggle/kaggle.json"
echo ""
echo "Then run the full pipeline:"
echo "  bash run.sh"
