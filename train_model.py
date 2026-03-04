"""
Complete training script for Breast Cancer Hybrid Detection Model.

Usage:
    python train_model.py

Expected data structure:
    data/
        train/
            benign/  (80% used for training)
            malignant/
        test/
            benign/  (only for final evaluation)
            malignant/

This script will:
1. Load training and test datasets from directories
2. Split training into 80% training + 20% validation
3. Build the hybrid model (EfficientNet + ViT)
4. Train with callbacks and monitoring
5. Evaluate on test set
6. Generate visualizations
7. Save the best model
"""

import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Setup GPU
from setup_gpu import setup_gpu, report_device
setup_gpu()

# Import modules
from src.preprocess import load_datasets_from_directories
from src.hybrid_model import (
    build_hybrid_model,
    compile_hybrid_model,
    print_model_summary
)
from src.train import (
    train_hybrid_model,
    evaluate_model,
    print_training_summary
)
from src.evaluate import create_evaluation_report


def verify_gpu():
    """Check GPU availability."""
    print("\n" + "="*80)
    print("GPU VERIFICATION")
    print("="*80)
    
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU(s) detected: {len(gpus)}")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu}")
    else:
        print("⚠ No GPU detected. Training will use CPU (slower)")
    
    print("="*80 + "\n")


def verify_data_structure(train_dir, test_dir):
    """
    Verify data directory structure.
    
    Expected:
    train/
        benign/
        malignant/
    test/
        benign/
        malignant/
    """
    print("\n" + "="*80)
    print("VERIFYING DATA STRUCTURE")
    print("="*80)
    
    required_dirs = [
        (train_dir, 'Training'),
        (test_dir, 'Test'),
    ]
    
    for dir_path, label in required_dirs:
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"{label} directory not found: {dir_path}")
        
        # Check for class subdirectories
        for class_name in ['benign', 'malignant']:
            class_dir = os.path.join(dir_path, class_name)
            if not os.path.exists(class_dir):
                raise FileNotFoundError(
                    f"Missing {class_name}/ in {label}: {class_dir}"
                )
            
            # Count images
            images = [f for f in os.listdir(class_dir) 
                     if f.endswith(('.png', '.jpg', '.jpeg'))]
            print(f"  {label}/{class_name}: {len(images)} images")
    
    print("\n✓ Data structure verified!")
    print("="*80 + "\n")


def load_data(train_dir='data/train', 
              test_dir='data/test',
              image_size=(224, 224),
              batch_size=32,
              val_split=0.2):
    """
    Load training, validation, and test datasets.
    
    Training set is split into:
    - 80% for training
    - 20% for validation (to monitor overfitting)
    
    Test set is used only for final evaluation.
    
    Args:
        train_dir: Path to training folder
        test_dir: Path to test folder
        image_size: Target size (default: 224x224)
        batch_size: Batch size (default: 32)
        val_split: Validation split (default: 0.2 = 20%)
        
    Returns:
        Dictionary with train_ds, val_ds, test_ds
    """
    print("\n" + "="*80)
    print("LOADING DATASETS")
    print("="*80)
    
    print(f"\nTraining directory: {train_dir}")
    print(f"Test directory: {test_dir}")
    print(f"Image size: {image_size}")
    print(f"Batch size: {batch_size}")
    print(f"Validation split: {val_split*100:.0f}% (from training set)")
    
    # Load datasets
    print("\nLoading datasets...")
    datasets = load_datasets_from_directories(
        train_dir=train_dir,
        test_dir=test_dir,
        image_size=image_size,
        batch_size=batch_size,
        val_split=val_split,
        seed=42
    )
    
    print("\n✓ Datasets loaded successfully!")
    print(f"  Training batches: {len(datasets['train'])}")
    print(f"  Validation batches: {len(datasets['val'])}")
    print(f"  Test batches: {len(datasets['test'])}")
    print("="*80 + "\n")
    
    return datasets


def main():
    """Main training pipeline."""
    
    print("\n" + "█"*80)
    print("█" + " "*78 + "█")
    print("█" + "   BREAST CANCER DETECTION - HYBRID MODEL TRAINING".center(78) + "█")
    print("█" + "   EfficientNetB0 + Vision Transformer with Feature Fusion".center(78) + "█")
    print("█" + " "*78 + "█")
    print("█"*80 + "\n")
    
    # Verify GPU
    verify_gpu()
    
    # Report which device will be used
    report_device()
    
    # Check TensorFlow version
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {tf.keras.__version__}\n")
    
    # ========== STEP 1: Verify Data Structure ==========
    print("\n[STEP 1/5] Verifying Data Structure")
    print("-"*80)
    
    try:
        verify_data_structure(
            train_dir='data/train',
            test_dir='data/test'
        )
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nExpected directory structure:")
        print("""
data/
├── train/
│   ├── benign/
│   │   └── *.png
│   └── malignant/
│       └── *.png
├── test/
│   ├── benign/
│   │   └── *.png
│   └── malignant/
│       └── *.png
        """)
        sys.exit(1)
    
    # ========== STEP 2: Load Data ==========
    print("\n[STEP 2/5] Loading Datasets")
    print("-"*80)
    
    try:
        datasets = load_data(
            train_dir='data/train',
            test_dir='data/test',
            image_size=(224, 224),
            batch_size=32,
            val_split=0.2
        )
        train_ds = datasets['train']
        val_ds = datasets['val']
        test_ds = datasets['test']
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        sys.exit(1)
    
    # ========== STEP 3: Build Model ==========
    print("\n[STEP 3/5] Building Hybrid Model")
    print("-"*80)
    
    try:
        hybrid_model, efficientnet_model, vit_model = build_hybrid_model(
            input_shape=(224, 224, 3),
            efficientnet_freeze_pct=0.7
        )
        
        hybrid_model = compile_hybrid_model(hybrid_model, learning_rate=1e-4)
        
        # Print architecture
        print_model_summary(hybrid_model, efficientnet_model, vit_model)
    except Exception as e:
        print(f"❌ Error building model: {e}")
        sys.exit(1)
    
    # ========== STEP 4: Train Model ==========
    print("\n[STEP 4/5] Training Model")
    print("-"*80)
    
    print("""
Data Split:
  - Training (80%): Used to update model weights
  - Validation (20%): Used to monitor overfitting and select best model
  - Test: Used ONLY for final evaluation after training

Training Configuration:
  - Epochs: 50 (with EarlyStopping, patience=8)
  - Batch size: 32
  - Learning rate: 1e-4 (with ReduceLROnPlateau)
  - Loss: Binary Crossentropy
  - Metrics: accuracy, auc, precision, recall
    """)
    
    history = hybrid_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=50,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=8,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'models/hybrid_400x_model.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ],
        verbose=1
    )
    
    # Print training summary
    print_training_summary(history)
    
    # ========== STEP 5: Evaluate on Test Set ==========
    print("\n[STEP 5/5] Evaluating Model on Test Set")
    print("-"*80)
    
    print("\nEvaluating on test set (which was NOT used during training)...")
    
    # Get predictions on test set
    y_pred_proba = []
    y_true = []
    
    for images, labels in test_ds:
        probs = hybrid_model.predict(images, verbose=0)
        y_pred_proba.extend(probs.flatten())
        y_true.extend(labels.numpy())
    
    y_pred_proba = np.array(y_pred_proba)
    y_true = np.array(y_true)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Calculate metrics
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, 
        f1_score, roc_auc_score, confusion_matrix
    )
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_proba)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n✓ Test Set Performance:")
    print(f"   Accuracy:  {accuracy*100:.2f}%")
    print(f"   Precision: {precision*100:.2f}%")
    print(f"   Recall:    {recall*100:.2f}%")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   AUC-ROC:   {auc:.4f}")
    print(f"\n   Confusion Matrix:")
    print(f"   [[{cm[0,0]:4d}, {cm[0,1]:4d}],")
    print(f"    [{cm[1,0]:4d}, {cm[1,1]:4d}]]")
    
    # ========== Final Summary ==========
    print("\n" + "="*80)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*80)
    
    print(f"\n✓ Model saved: models/hybrid_400x_model.h5")
    print(f"\n✓ Test Set Performance:")
    print(f"   - Accuracy:  {accuracy*100:.2f}%")
    print(f"   - Precision: {precision*100:.2f}%")
    print(f"   - Recall:    {recall*100:.2f}%")
    print(f"   - F1 Score:  {f1:.4f}")
    print(f"   - AUC-ROC:   {auc:.4f}")
    
    print("\n✓ Next steps:")
    print("   1. Review test set metrics above")
    print("   2. Run Streamlit app: streamlit run app.py")
    print("   3. Upload test images to validation page")
    
    print("\n" + "="*80)
    print("🎉 Training pipeline completed successfully!")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
