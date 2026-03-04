"""
Utility functions for breast cancer detection system.
Includes loading models, making predictions, and helper functions.
"""

import tensorflow as tf
import numpy as np
import os
from pathlib import Path


def load_hybrid_model(model_path='models/hybrid_400x_model.h5'):
    """
    Load the trained hybrid model from disk.
    
    Args:
        model_path: Path to the saved model file
        
    Returns:
        Loaded Keras model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print(f"Model loaded successfully!")
    
    return model


def predict_malignancy(model, image_array, threshold=0.5):
    """
    Make malignancy prediction on a single image.
    
    Args:
        model: Trained hybrid model
        image_array: Preprocessed image (224x224x3, 0-1 range)
        threshold: Classification threshold (default: 0.5)
        
    Returns:
        Dictionary with prediction results
    """
    # Expand dimensions for batch
    image_batch = np.expand_dims(image_array, axis=0)
    
    # Get prediction probability
    probability = model.predict(image_batch, verbose=0)[0][0]
    
    # Classify
    is_malignant = probability > threshold
    
    # Calculate confidence
    confidence = probability if is_malignant else (1 - probability)
    
    return {
        'probability': float(probability),
        'is_malignant': bool(is_malignant),
        'confidence': float(confidence),
        'class': 'Malignant' if is_malignant else 'Benign',
        'benign_prob': float(1 - probability),
        'malignant_prob': float(probability)
    }


def get_risk_level(malignancy_probability):
    """
    Determine risk level based on malignancy probability.
    
    Risk levels:
    - High Risk: ≥ 85%
    - Moderate Risk: 60-85%
    - Low Risk: < 60%
    
    Args:
        malignancy_probability: Probability value (0-1)
        
    Returns:
        Dictionary with risk level and details
    """
    prob = malignancy_probability * 100
    
    if prob >= 85:
        risk_level = 'HIGH RISK'
        color = 'red'
        advice = 'Immediate medical consultation recommended'
    elif prob >= 60:
        risk_level = 'MODERATE RISK'
        color = 'orange'
        advice = 'Medical consultation recommended within 1-2 weeks'
    else:
        risk_level = 'LOW RISK'
        color = 'green'
        advice = 'Continue regular monitoring'
    
    return {
        'level': risk_level,
        'probability': prob,
        'color': color,
        'advice': advice
    }


def get_model_info():
    """
    Get comprehensive model information.
    
    Returns:
        Dictionary with model details
    """
    return {
        'name': 'Hybrid EfficientNet + ViT Breast Cancer Detector',
        'version': '1.0',
        'dataset': 'BreaKHis 400X magnification',
        'classes': ['Benign', 'Malignant'],
        'input_size': (224, 224, 3),
        'branches': {
            'cnn': {
                'name': 'EfficientNetB0',
                'weights': 'ImageNet',
                'frozen_layers': '70%',
                'output_dim': 1280
            },
            'transformer': {
                'name': 'Vision Transformer B16',
                'weights': 'ImageNet',
                'trainable': True,
                'output_dim': 768
            }
        },
        'fusion_type': 'Feature-level concatenation',
        'total_fusion_dim': 2048,
        'training_config': {
            'loss': 'binary_crossentropy',
            'optimizer': 'Adam',
            'learning_rate': 1e-4,
            'batch_size': 16,
            'epochs': 50,
            'metrics': ['accuracy', 'auc', 'precision', 'recall']
        }
    }


def get_dataset_statistics():
    """
    Get BreaKHis dataset information.
    
    Returns:
        Dictionary with dataset details
    """
    return {
        'dataset_name': 'Breast Cancer Histopathology Images (BreaKHis)',
        'magnification_used': '400X only',
        'classes': {
            'benign': 'Non-cancerous tissue',
            'malignant': 'Cancerous tissue'
        },
        'image_info': {
            'format': 'PNG',
            'original_size': '768x769 pixels',
            'model_input_size': '224x224 pixels',
            'color_space': 'RGB'
        },
        'preprocessing': {
            'resize': '224x224 (cubic interpolation)',
            'enhancement': 'CLAHE (Contrast Limited AHE)',
            'normalization': '[0, 1] range',
        },
        'train_val_test_split': {
            'training': '80%',
            'validation': '10%',
            'testing': '10%'
        },
        'augmentation': {
            'rotation': '±30°',
            'flip_horizontal': True,
            'flip_vertical': True,
            'zoom': '0.8-1.2x',
            'brightness': '0.8-1.2x'
        }
    }


def create_prediction_report(image_path, prediction, gradcam_result=None):
    """
    Create a detailed prediction report.
    
    Args:
        image_path: Path to analyzed image
        prediction: Prediction result dictionary
        gradcam_result: Grad-CAM analysis result
        
    Returns:
        Formatted report string
    """
    report = f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║     BREAST CANCER DETECTION - PREDICTION REPORT              ║
    ╚══════════════════════════════════════════════════════════════╝
    
    Image: {os.path.basename(image_path)}
    
    ┌──────────────────────────────────────────────────────────────┐
    │ PREDICTION RESULTS                                           │
    └──────────────────────────────────────────────────────────────┘
    
    Final Diagnosis:    {prediction['class']}
    Confidence:         {prediction['confidence']*100:.2f}%
    
    Benign Probability:     {prediction['benign_prob']*100:.2f}%
    Malignant Probability:  {prediction['malignant_prob']*100:.2f}%
    
    ┌──────────────────────────────────────────────────────────────┐
    │ RISK ASSESSMENT                                              │
    └──────────────────────────────────────────────────────────────┘
    
    Risk Level: {get_risk_level(prediction['probability'])['level']}
    """
    
    if gradcam_result:
        report += f"""
    
    ┌──────────────────────────────────────────────────────────────┐
    │ VISUALIZATION ANALYSIS                                       │
    └──────────────────────────────────────────────────────────────┘
    
    {gradcam_result.get('explanation', 'Visualization generated')}
    """
    
    report += f"""
    
    ┌──────────────────────────────────────────────────────────────┐
    │ DISCLAIMER                                                   │
    └──────────────────────────────────────────────────────────────┘
    
    This is an AI prediction based on image analysis. Professional
    medical diagnosis by qualified pathologists is required for
    clinical decision-making.
    
    ═══════════════════════════════════════════════════════════════
    """
    
    return report


if __name__ == '__main__':
    print("Utils module loaded successfully")
