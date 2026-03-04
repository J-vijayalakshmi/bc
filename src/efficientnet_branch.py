"""
EfficientNet branch for hybrid breast cancer detection model.
Uses pretrained EfficientNetB0 from ImageNet for feature extraction.
"""

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model


def build_efficientnet_branch(input_shape=(224, 224, 3), freeze_percentage=0.7):
    """
    Build EfficientNet branch for feature extraction.
    
    Architecture:
    - Load pretrained EfficientNetB0
    - Freeze first 70% of layers
    - Fine-tune remaining layers
    - Add GlobalAveragePooling2D for feature extraction
    
    Args:
        input_shape: Input image shape (default: 224x224x3)
        freeze_percentage: Percentage of layers to freeze (default: 0.7)
        
    Returns:
        Model that outputs feature embeddings
    """
    # Load pretrained EfficientNetB0
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Calculate number of layers to freeze
    n_layers = len(base_model.layers)
    freeze_until = int(n_layers * freeze_percentage)
    
    # Freeze first 70% of layers
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    
    # Make remaining layers trainable
    for layer in base_model.layers[freeze_until:]:
        layer.trainable = True
    
    # Create model with feature extraction head
    inputs = tf.keras.Input(shape=input_shape)
    
    # Pass through EfficientNet
    x = base_model(inputs, training=True)
    
    # Global average pooling to get feature vector
    features = GlobalAveragePooling2D()(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=features, name='efficientnet_branch')
    
    return model, base_model


def get_efficientnet_config():
    """
    Get EfficientNet configuration details.
    
    Returns:
        Dictionary with model configuration
    """
    return {
        'name': 'EfficientNetB0',
        'source': 'TensorFlow Applications',
        'weights': 'imagenet',
        'input_shape': (224, 224, 3),
        'output_features': 1280,
        'freeze_percentage': 0.7,
        'include_top': False,
        'parameters': 5_300_000  # Approximate
    }


if __name__ == '__main__':
    # Test the branch
    print("Building EfficientNet branch...")
    model, base = build_efficientnet_branch()
    print(f"EfficientNet model created")
    print(f"Output shape: {model.output_shape}")
    print(f"Trainable layers: {sum(1 for l in base.layers if l.trainable)}")
