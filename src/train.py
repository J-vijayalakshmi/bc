"""
Training module for hybrid breast cancer detection model.
Handles training pipeline with callbacks and monitoring.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
import os


def create_callbacks(model_save_path='models/hybrid_400x_model.h5'):
    """
    Create training callbacks for optimal model training.
    
    Callbacks:
    1. EarlyStopping: Stop if validation loss doesn't improve for 8 epochs
    2. ReduceLROnPlateau: Reduce learning rate if validation loss plateaus
    3. ModelCheckpoint: Save best model based on validation loss
    
    Args:
        model_save_path: Path to save the best model
        
    Returns:
        List of callback objects
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            model_save_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1,
            save_weights_only=False
        )
    ]
    
    return callbacks


def train_hybrid_model(model, train_data, val_data, 
                      epochs=50, batch_size=16,
                      model_save_path='models/hybrid_400x_model.h5',
                      verbose=1):
    """
    Train the hybrid model with the given training and validation data.
    
    Training parameters:
    - Epochs: 50
    - Batch size: 16 or 32
    - Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    
    Args:
        model: Compiled hybrid model
        train_data: Tuple of (X_train, y_train)
        val_data: Tuple of (X_val, y_val)
        epochs: Maximum training epochs (default: 50)
        batch_size: Batch size for training (default: 16)
        model_save_path: Path to save best model
        verbose: Verbosity level for training output
        
    Returns:
        Training history object
    """
    X_train, y_train = train_data
    X_val, y_val = val_data
    
    print("\n" + "="*80)
    print("TRAINING HYBRID BREAST CANCER DETECTION MODEL")
    print("="*80)
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Batch size: {batch_size}")
    print(f"Max epochs: {epochs}")
    print(f"Model save path: {model_save_path}")
    print("="*80 + "\n")
    
    # Create callbacks
    callbacks = create_callbacks(model_save_path)
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose
    )
    
    return history


def evaluate_model(model, X_test, y_test, batch_size=32):
    """
    Comprehensive evaluation of the trained model.
    
    Metrics calculated:
    - Accuracy
    - AUC-ROC
    - F1 Score
    - Confusion Matrix
    - Precision & Recall
    
    Args:
        model: Trained hybrid model
        X_test: Test images
        y_test: Test labels
        batch_size: Batch size for evaluation
        
    Returns:
        Dictionary with evaluation metrics
    """
    print("\n" + "="*80)
    print("MODEL EVALUATION ON TEST SET")
    print("="*80)
    
    # Get predictions
    y_pred_proba = model.predict(X_test, batch_size=batch_size, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # Calculate metrics
    accuracy = np.mean(y_pred == y_test)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    # Extract confusion matrix elements
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Print results
    print(f"\nAccuracy:    {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"AUC-ROC:     {auc_score:.4f}")
    print(f"F1 Score:    {f1:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"           Benign    Malignant")
    print(f"Actual Benign  {tn:4d}      {fp:4d}")
    print(f"       Malignant {fn:4d}      {tp:4d}")
    
    print("\nClass Distribution:")
    print(f"True Benign:    {np.sum(y_test == 0)}")
    print(f"True Malignant: {np.sum(y_test == 1)}")
    print("="*80 + "\n")
    
    return {
        'accuracy': accuracy,
        'auc': auc_score,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def print_training_summary(history):
    """
    Print training summary from history object.
    
    Args:
        history: Keras training history object
    """
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    
    epochs_trained = len(history.history['loss'])
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    best_epoch = np.argmin(history.history['val_loss']) + 1
    best_val_loss = np.min(history.history['val_loss'])
    
    print(f"\nEpochs trained: {epochs_trained}")
    print(f"Best epoch: {best_epoch}")
    print(f"\nFinal training metrics:")
    print(f"  Loss:     {final_train_loss:.4f}")
    print(f"  Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
    
    print(f"\nFinal validation metrics:")
    print(f"  Loss:     {final_val_loss:.4f}")
    print(f"  Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
    
    print(f"\nBest validation loss: {best_val_loss:.4f} (at epoch {best_epoch})")
    print("="*80 + "\n")


if __name__ == '__main__':
    print("Training module loaded successfully")
