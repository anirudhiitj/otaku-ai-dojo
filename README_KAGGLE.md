#  OTAKU AI DOJO - Kaggle Submission Ready!

##  What's Ready

Your self-contained Kaggle notebook is ready in: **colab.ipynb**

###  Notebook Features
-  **Auto-detects GPU** -> automatically sets batch size, precision (bf16/fp16)
-  **Robust path finding** -> finds data at any Kaggle path location  
-  **Full training pipeline** -> EVA02-Large with MixUp, CutMix, label smoothing
-  **5-pass TTA** -> Test-Time Augmentation for better predictions
-  **Auto submission** -> generates submission.csv ready to upload
-  **Error handling** -> handles missing files, dataset structure variations

---

##  3-Step Setup

### Step 1 Upload Notebook to Kaggle
1. Go to: https://www.kaggle.com/code/anirudhdhoot/create/notebook
2. Click **"Upload Notebook"**
3. Select **colab.ipynb** 
4. Done!

### Step 2 Attach the Dataset
This is **CRITICAL** - notebook won't run without it!

1. In your notebook editor, click **"Add Data"** (right side panel)
2. Search for: **"otaku-ai-dojo"**
3. Add the **official competition dataset**
4. Wait for attachment to complete

### Step 3 Run Everything
1. Click **"Run All"** button (or Ctrl+Shift+Enter)
2. Wait for execution (2-3 hours on T4, depends on GPU)
3.  Done! `submission.csv` is saved

---

##  Submit Your Results

When the notebook finishes:
1. Go to: https://www.kaggle.com/competitions/otaku-ai-dojo
2. Click **"Make a Submission"**
3. Upload the `submission.csv` file from your notebook
4. Watch your score appear on the leaderboard!

---

##  Configuration Options

Open **Cell 3** in the notebook to adjust:

```python
# SPEED UP TRAINING
MODEL_KEY = "convnext_large"  # Faster than eva02_large
IMG_SIZE = 384                # Smaller = faster (default 448)
EPOCHS = 12                   # Fewer epochs = faster (default 30)
TTA_PASSES = 1                # Skip TTA for speed (default 5)

# BETTER ACCURACY (takes longer)
MODEL_KEY = "eva02_large"     # Default (slower but better)
IMG_SIZE = 448                # Larger = more detail
EPOCHS = 60                   # More training
TTA_PASSES = 5                # More augmentation passes
```

---

##  Troubleshooting

###  Error: "Cannot find competition data"
**Problem:** Dataset not attached  
**Solution:**
- Click "Add Data" in notebook
- Search for and add "otaku-ai-dojo" competition dataset
- Re-run the notebook

###  Error: "No training images found"
**Problem:** Wrong path or dataset structure  
**Solution:**
- The notebook auto-detects paths - just make sure dataset is attached
- Expected structure: `/kaggle/input/*/train/` and `/kaggle/input/*/test/`

###  Error: "ModuleNotFoundError: timm"
**Problem:** Module auto-installed but missing  
**Solution:**
- Already handled by the notebook (runs `!pip install timm`)
- If error persists, add at top of notebook:
  ```python
  !pip install -q timm pandas scikit-learn Pillow
  ```

###  "Training is taking too long"
**Solution:**
- Reduce `EPOCHS` (from 30 to 12)
- Reduce `IMG_SIZE` (from 448 to 384)
- Use faster model: `MODEL_KEY = "convnext_large"`
- Reduce `TTA_PASSES` (from 5 to 1)

###  "Out of memory" error
**Solution:**
- Reduce `IMG_SIZE` -> `384` (saves ~30% memory)
- Reduce `BATCH_SIZE` manually in code
- Use faster model like `"efficientnetv2_l"`

---

##  What To Expect

### Training Output
```
 Searching for competition data...
   Found: /kaggle/input/competitions/otaku-ai-dojo

  GPU: Tesla T4 x1 (16GB)
 Batch: 24 (grad_accum=4)
 Model: eva02_large 448px 30ep

 Label map: 630 classes

=====================================
TRAINING EVA02_LARGE
=====================================
Train: 50,000 samples  |  Val: 5,500 samples

Ep   TrLoss   VaLoss   MacroF1    Time
  1   2.1452   1.8934   0.71521    45s  
  2   1.5231   1.3456   0.82341    48s
  3   1.2154   1.1234   0.85123    48s  
  ...
  30   0.3421   0.4156   0.89647    52s

 Best F1: 0.89647

============================================================
TTA INFERENCE (5 passes)
============================================================
  Pass 1/5 - 44737 images
  Pass 2/5 - 44737 images
  ...

============================================================
 SUBMISSION READY!
============================================================
Path: /kaggle/working/submission.csv
Rows: 44,737
Classes: 630

First 5 rows:
          id  label_id
0   00000.jpg         0
1   00001.jpg       127
2   00002.jpg        42
...

 Ready to submit on Kaggle!
```

---

##  Pro Tips

### For Better Accuracy
- Train for more epochs (increase `EPOCHS` to 60)
- Use larger model (`eva02_large` is good, `convnext_xxlarge` is better but slower)
- Use higher resolution (`IMG_SIZE = 448`)
- Use more TTA passes (`TTA_PASSES = 5`)

### For Faster Training
- Use smaller images: `IMG_SIZE = 384`
- Fewer epochs: `EPOCHS = 12`  
- Faster model: `MODEL_KEY = "convnext_large"`
- Skip TTA: `TTA_PASSES = 1`
- Can still do ensemble with multiple models!

### Multi-Model Ensemble
1. Train multiple models with different configs
2. Save each checkpoint
3. Run inference for each
4. Average predictions (code included in notebook for probs)

---

##  In Your Directory

```
colab.ipynb          <- Upload THIS to Kaggle
KAGGLE_SETUP.md      <- Detailed setup guide
QUICK_START.sh       <- Quick reference
```

---

##  You're All Set!

**Just upload `colab.ipynb` to Kaggle, attach the dataset, and run!**

Everything else happens automatically:
-  GPU detection
-  Data loading
-  Model training
-  TTA inference
-  Submission generation

**Good luck at OTAKU AI DOJO! **
