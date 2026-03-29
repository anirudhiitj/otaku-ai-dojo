#!/bin/bash
# Download best_model.pth from Kaggle notebook

cd /mnt/raid/rl_gaming/RL4VLM2/otaku-ai-dojo

# Create directory
mkdir -p runs/eva02_large

echo "🔄 Attempting to download model from Kaggle..."

# Try method 1: Direct Kaggle API call
echo "Method 1: Using kaggle kernels pull..."
kaggle kernels pull anirudhdhoot/notebook92eb04cc4b -p ./temp_kernel 2>&1

if [ -f "./temp_kernel/best_model.pth" ]; then
    echo "✅ Found model in kernel output"
    mv ./temp_kernel/best_model.pth runs/eva02_large/best_model.pth
    rm -rf ./temp_kernel
    echo "✅ Model saved to: runs/eva02_large/best_model.pth"
    ls -lh runs/eva02_large/best_model.pth
else
    echo "⚠️  Method 1 failed, trying alternative..."
    
    # Try method 2: Check if it's in a dataset
    echo "Method 2: Checking Kaggle datasets..."
    # You may need to provide the dataset name/owner here
    
    echo "❌ Could not auto-download model"
    echo ""
    echo "📋 Manual steps:"
    echo "1. Go to: https://www.kaggle.com/code/anirudhdhoot/notebook92eb04cc4b"
    echo "2. Copy the best_model.pth output"
    echo "3. Upload to: /mnt/raid/rl_gaming/RL4VLM2/otaku-ai-dojo/runs/eva02_large/best_model.pth"
    echo ""
    echo "Or use kaggle CLI:"
    echo "  kaggle datasets download <dataset_name> -p ./runs/eva02_large/"
fi
