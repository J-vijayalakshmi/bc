"""
Evaluation module for generating comprehensive model evaluation metrics and visualizations.
Includes confusion matrix, ROC curve, precision-recall metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, 
    precision_recall_curve, f1_score, classification_report
)


def generate_confusion_matrix_plot(y_true, y_pred, save_path=None):
    """
    Generate and plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the figure
        
    Returns:
        Confusion matrix array
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           ylabel='True label',
           xlabel='Predicted label')
    
    ax.set_xticklabels(['Benign', 'Malignant'])
    ax.set_yticklabels(['Benign', 'Malignant'])
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return cm


def generate_roc_curve(y_true, y_pred_proba, save_path=None):
    """
    Generate and plot ROC curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save the figure
        
    Returns:
        Dictionary with FPR, TPR, AUC
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, 
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Chance')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc}


def generate_precision_recall_curve(y_true, y_pred_proba, save_path=None):
    """
    Generate and plot precision-recall curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save the figure
        
    Returns:
        Dictionary with precision, recall, AP
    """
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    
    # Calculate area under curve (AP)
    ap = auc(recall, precision)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color='darkblue', lw=2,
            label=f'PR curve (AP = {ap:.3f})')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return {'precision': precision, 'recall': recall, 'ap': ap}


def generate_metrics_report(y_true, y_pred):
    """
    Generate detailed classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        String with detailed report
    """
    return classification_report(
        y_true, y_pred,
        target_names=['Benign', 'Malignant'],
        digits=4
    )


def plot_training_history(history, save_path=None):
    """
    Plot training history (loss and accuracy).
    
    Args:
        history: Keras training history
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    axes[0].plot(history.history['loss'], label='Training Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_evaluation_report(history, y_test, y_pred, y_pred_proba,
                            save_dir='results/'):
    """
    Create comprehensive evaluation report with all plots.
    
    Args:
        history: Training history
        y_test: Test labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        save_dir: Directory to save plots
        
    Returns:
        Dictionary with all evaluation results
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # Generate all plots
    plot_training_history(history, 
                         os.path.join(save_dir, 'training_history.png'))
    
    generate_confusion_matrix_plot(y_test, y_pred,
                                  os.path.join(save_dir, 'confusion_matrix.png'))
    
    roc_data = generate_roc_curve(y_test, y_pred_proba,
                                 os.path.join(save_dir, 'roc_curve.png'))
    
    pr_data = generate_precision_recall_curve(y_test, y_pred_proba,
                                             os.path.join(save_dir, 'pr_curve.png'))
    
    report = generate_metrics_report(y_test, y_pred)
    
    return {
        'roc': roc_data,
        'precision_recall': pr_data,
        'report': report,
        'save_dir': save_dir
    }


if __name__ == '__main__':
    print("Evaluation module loaded successfully")
