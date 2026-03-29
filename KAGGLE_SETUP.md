#  OTAKU AI DOJO - Kaggle Notebook Setup Guide

> For: **anirudhdhoot** - Kaggle ID: anirudhdhoot

##  Step-by-Step Setup

### 1. **Upload the Notebook**
- Go to https://www.kaggle.com/code/anirudhdhoot/create/notebook
- Click "Upload Notebook" 
- Upload the file: `colab.ipynb`

### 2. **Attach the Competition Data**
This is **CRITICAL** - your notebook won't work without the dataset!

- In the notebook editor, click **"Add Data"** button (right side panel)
- Search for **"otaku-ai-dojo"**
- Add the official competition dataset

Your notebook should now show `/kaggle/input/...` with the data.

### 3. **Enable GPU** (Recommended)
- Click **" Settings"** (top right)
- Under **"Accelerator"**, select **GPU** (T4, P100, or A100)
- Click **"Save"**

### 4. **Run All Cells**
- Click **> Run All** (or press Ctrl+Shift+Enter)
- Wait for execution to complete

---

##  Troubleshooting

###  Error: "Cannot find competition data"
**Problem:** Dataset not attached
**Solution:**
1. Click "Add Data" in notebook
2. Search for "otaku-ai-dojo"
3. Add the official Kaggle competition dataset
4. Re-run the notebook

###  Error: "Label map not found"
**Problem:** `label_mapping.csv` missing
**Solution:** This file should come with the dataset. If not:
- The notebook will auto-generate it from the directory structure
- No action needed - it handles this automatically

###  Error: "No training images found"
**Problem:** Train directory structure wrong
**Solution:** Expected structure:
```
/kaggle/input/competitions/otaku-ai-dojo/
|-- train/
|   |-- Acheron/
|   |   |-- image1.jpg
|   |   |-- image2.jpg
|   |   \-- ...
|   |-- Aerith_Gainsborough/
|   |   \-- ...
|   \-- ... (630 character directories)
|-- test/
|   |-- 00000.jpg
|   |-- 00001.jpg
|   \-- ...
\-- label_mapping.csv (optional)
```

###  "ModuleNotFoundError: No module named 'timm'"
**Solution:** The notebook auto-installs it. If error persists:
- Add a cell at the top with: `!pip install -q timm`
- Re-run

###  Training takes too long?
**Speed up:**
- Change `EPOCHS = 30` -> `EPOCHS = 12` (faster subset)
- Change `TTA_PASSES = 5` -> `TTA_PASSES = 1` (skip augmentation)
- Change `IMG_SIZE = 448` -> `IMG_SIZE = 384` (smaller images)

---

##  Quick Config Edits

Open **Cell 3** (Configuration) to adjust:

```python
MODEL_KEY    = "eva02_large"   # Fast: "convnext_large", "vit_large"
EPOCHS       = 30              # Reduce for speed
BATCH_SIZE   = (auto-detected) # Don't change unless needed
IMG_SIZE     = 448             # Reduce to 384 for speed
TTA_PASSES   = 5               # Reduce to 1-2 for speed
PRETRAINED_CKPT = None         # Set to your checkpoint path to skip training
```

---

##  Features Included

 Auto GPU detection & batch size tuning  
 Heavy augmentation (MixUp, CutMix, RandAugment, RandomErasing)  
 Label smoothing cross-entropy  
 Stratified train/val split  
 Weighted sampler (handles class imbalance)  
 5-pass Test-Time Augmentation (TTA)  
 Automatic submission.csv generation  

---

##  Expected Output

After running all cells, you'll see:
```
 Data paths validated!
  Root   : /kaggle/input/competitions/otaku-ai-dojo
  Train  : .../train  (630 classes)
  Test   : .../test   (44737 images)

Ep   TrLoss   VaLoss   MacroF1    Acc        LR        Time
...
  1   2.1452   1.8934   0.71521    0.7205   5.00e-04   45s  
  2   1.5231   1.3456   0.82341    0.8244   4.98e-04   48s
...
[Training complete]

TTA INFERENCE  (5 passes)
  Pass 1/5 - 44737 images
  Pass 2/5 - 44737 images
  ...

SUBMISSION SAVED -> /kaggle/working/submission.csv
 Done! submission.csv is ready for Kaggle.
```

---

##  Submit to Kaggle

When complete, your `submission.csv` is saved to `/kaggle/working/`

**To submit:**
1. Go to the competition: https://www.kaggle.com/competitions/otaku-ai-dojo
2. Click **"Make a submission"**
3. Upload the `submission.csv` file from your notebook output
4. Done! 

---

##  Pro Tips

**Faster Iteration:**
- Set `PRETRAINED_CKPT = "/path/to/your/trained/checkpoint"` to skip training
- Just run TTA inference and submit

**Better Accuracy:**
- Increase `EPOCHS` (60+ for best results)
- Try different models: `"convnext_xxlarge"`, `"vit_large"`, `"swin_large"`
- Reduce `TTA_PASSES` only if you have time constraints

**Multi-Stage Ensembling:**
- Train multiple models and average their predictions
- Save probabilities: `.npy` files are generated automatically

---

**Questions?** Check the notebook cells for inline comments explaining each step.

Good luck at the competition! 

