"""
Hybrid model combining EfficientNet and Vision Transformer with feature-level fusion.
Implements proper feature fusion without stacking CNN output into ViT.
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Concatenate, Dense, Dropout, 
    GlobalAveragePooling2D, Reshape
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from .efficientnet_branch import build_efficientnet_branch
from .vit_branch import build_vit_branch


def build_hybrid_model(input_shape=(224, 224, 3), 
                      efficientnet_freeze_pct=0.7,
                      vit_model_url=None):
    """
    Build hybrid CNN-ViT model with feature-level fusion.
    
    Architecture:
    1. EfficientNet branch: extracts CNN features (1280-dim)
    2. ViT branch: extracts transformer features (768-dim)
    3. Feature fusion: Concatenate features (2048-dim total)
    4. Dense layers: Process fused features
    5. Output: Binary classification (Sigmoid)
    
    IMPORTANT: NO stacking of CNN output into ViT.
    Both branches process the same input image independently,
    then features are concatenated at the end.
    
    Args:
        input_shape: Input image shape (default: 224x224x3)
        efficientnet_freeze_pct: Percentage of EfficientNet layers to freeze
        vit_model_url: URL to ViT model on TensorFlow Hub
        
    Returns:
        Compiled hybrid model ready for training
    """
    # Create input layer
    image_input = Input(shape=input_shape, name='image_input')
    
    # Branch 1: EfficientNet
    print("Building EfficientNet branch...")
    efficientnet_model, _ = build_efficientnet_branch(
        input_shape=input_shape,
        freeze_percentage=efficientnet_freeze_pct
    )
    efficientnet_features = efficientnet_model(image_input)
    print(f"EfficientNet output shape: {efficientnet_features.shape}")
    
    # Branch 2: Vision Transformer
    print("Building Vision Transformer branch...")
    vit_model = build_vit_branch(
        input_shape=input_shape,
        vit_model_url=vit_model_url
    )
    vit_features = vit_model(image_input)
    print(f"ViT output shape: {vit_features.shape}")
    
    # Feature-level fusion
    print("Fusing features...")
    fused_features = Concatenate(name='feature_fusion')(
        [efficientnet_features, vit_features]
    )
    print(f"Fused features shape: {fused_features.shape}")
    
    # Classification head
    x = Dense(256, activation='relu', name='fusion_dense_1')(fused_features)
    x = Dropout(0.5, name='dropout_1')(x)
    x = Dense(128, activation='relu', name='fusion_dense_2')(x)
    x = Dropout(0.3, name='dropout_2')(x)
    
    # Output layer - Binary classification
    output = Dense(1, activation='sigmoid', name='malignancy_prediction')(x)
    
    # Create full model
    hybrid_model = Model(inputs=image_input, outputs=output, name='hybrid_cancer_detector')
    
    return hybrid_model, efficientnet_model, vit_model


def compile_hybrid_model(model, learning_rate=1e-4):
    """
    Compile hybrid model with appropriate loss and metrics for binary classification.
    
    Loss: binary_crossentropy
    Optimizer: Adam with learning rate 1e-4
    Metrics: Accuracy, AUC, Precision, Recall
    
    Args:
        model: Keras model to compile
        learning_rate: Adam optimizer learning rate (default: 1e-4)
        
    Returns:
        Compiled model
    """
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=learning_rate),
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )
    
    return model


def get_hybrid_model_config():
    """
    Get hybrid model configuration details.
    
    Returns:
        Dictionary with model configuration
    """
    return {
        'name': 'Hybrid EfficientNet + ViT',
        'branches': ['EfficientNetB0', 'ViT-B16'],
        'fusion_type': 'Feature-level Concatenation',
        'fusion_dim': 2048,  # 1280 (EfficientNet) + 768 (ViT)
        'input_shape': (224, 224, 3),
        'loss_function': 'binary_crossentropy',
        'optimizer': 'Adam',
        'learning_rate': 1e-4,
        'metrics': ['accuracy', 'auc', 'precision', 'recall'],
        'total_parameters': 91_300_000,  # Approximate
        'binary_classification': True,
        'classes': ['Benign', 'Malignant']
    }


def print_model_summary(model, efficientnet_model, vit_model):
    """
    Print detailed model summary and architecture.
    
    Args:
        model: Hybrid model
        efficientnet_model: EfficientNet branch
        vit_model: ViT branch
    """
    print("\n" + "="*80)
    print("HYBRID CANCER DETECTION MODEL - ARCHITECTURE SUMMARY")
    print("="*80)
    
    print("\n[1] EfficientNetB0 Branch:")
    print(f"    Output shape: {efficientnet_model.output_shape}")
    print(f"    Trainable params: {efficientnet_model.count_params():,}")
    
    print("\n[2] Vision Transformer (ViT-B16) Branch:")
    print(f"    Output shape: {vit_model.output_shape}")
    print(f"    Trainable params: {vit_model.count_params():,}")
    
    print("\n[3] Feature Fusion + Classification Head:")
    print("    - Concatenate(EfficientNet + ViT features)")
    print("    - Dense(256, relu)")
    print("    - Dropout(0.5)")
    print("    - Dense(128, relu)")
    print("    - Dropout(0.3)")
    print("    - Dense(1, sigmoid)")
    
    print("\n[4] Full Hybrid Model:")
    print(f"    Total trainable params: {model.count_params():,}")
    print(f"    Output shape: {model.output_shape}")
    
    print("\n[5] Compilation Details:")
    print(f"    Loss: binary_crossentropy")
    print(f"    Optimizer: Adam(lr=1e-4)")
    print(f"    Metrics: accuracy, auc, precision, recall")
    print("="*80 + "\n")


if __name__ == '__main__':
    print("Building hybrid model...")
    try:
        model, eff_model, vit_model = build_hybrid_model()
        model = compile_hybrid_model(model)
        print_model_summary(model, eff_model, vit_model)
        print("Model built successfully!")
    except Exception as e:
        print(f"Build process: {e}")
        print("Note: Full build requires internet for TF Hub and TensorFlow GPU")
