# Otaku AI Dojo

Training and inference pipeline for the Kaggle **Otaku AI Dojo** multi-class image classification challenge (630 classes, macro F1 metric).

This repository includes:
- End-to-end training code (`src/`) for timm-based backbones (EVA02, ConvNeXt, ViT, EfficientNet)
- Inference and ensembling utilities
- Kaggle-ready notebooks and setup notes
- Config files for model variants

## Project Structure

```text
otaku-ai-dojo/
|- src/
|  |- dataset.py
|  |- eda.py
|  |- ensemble.py
|  |- inference.py
|  |- losses.py
|  |- model.py
|  \- train.py
|- configs/
|  |- convnext_large.yaml
|  |- efficientnet_v2.yaml
|  \- vit_large.yaml
|- notebooks/
|  \- quickstart.ipynb
|- colab.ipynb
|- fast_infer.py
|- inference_ready.py
|- run.sh
|- setup.py
|- PLAN.md
\- README_KAGGLE.md
```

## Quick Start

### 1) Create environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e .
```

### 2) Prepare data

Expected layout:

```text
data/
|- train/
|- test/
\- label_mapping.csv
```

You can download competition data with Kaggle CLI (after configuring credentials):

```bash
kaggle competitions download -c otaku-ai-dojo -p data
```

### 3) Run EDA

```bash
python src/eda.py --data_dir data --out_dir eda_output --n_samples 32
```

### 4) Train

```bash
python src/train.py \
  --data_dir data \
  --label_map eda_output/label_map.json \
  --model eva02_large \
  --img_size 448 \
  --epochs 30 \
  --batch_size 32 \
  --output_dir runs/eva02_large
```

### 5) Inference

```bash
python src/inference.py \
  --data_dir data \
  --label_map eda_output/label_map.json \
  --checkpoint runs/eva02_large/best_model.pth \
  --model eva02_large \
  --img_size 448 \
  --output_dir runs/eva02_large
```

### 6) Ensemble

```bash
python src/ensemble.py \
  --probs_dirs runs/eva02_large runs/convnext_xxlarge \
  --label_map eda_output/label_map.json \
  --weights 0.55 0.45 \
  --output_dir runs/ensemble
```

## Kaggle Notebook Workflow

If you want a self-contained notebook run:
- Upload `colab.ipynb` to Kaggle
- Attach the Otaku AI Dojo competition dataset
- Run all cells

See:
- `README_KAGGLE.md`
- `KAGGLE_SETUP.md`

## Dependencies

Core packages are declared in `setup.py`:
- torch, torchvision
- timm
- numpy, pandas, scipy
- scikit-learn
- Pillow
- matplotlib
- tqdm

## Notes

- Large artifacts (checkpoints, logs, local venvs, data dumps) are intentionally ignored by `.gitignore`.
- Keep Kaggle credentials out of git (`kaggle.json`, `.env`, secrets).

## License

No explicit license file is included yet. Add one before open-source distribution.