"""
Vision Transformer (ViT) branch for hybrid breast cancer detection model.
Uses pretrained ViT-B16 from TensorFlow Hub for feature extraction.
"""

import tensorflow as tf
import tensorflow_hub as hub


def build_vit_branch(input_shape=(224, 224, 3), vit_model_url=None):
    """
    Build Vision Transformer branch for feature extraction.
    
    Uses pretrained ViT-B16 from TensorFlow Hub.
    
    Architecture:
    - Load pretrained ViT-B16 from TensorFlow Hub
    - Extract feature embeddings
    - Fine-tune with trainable=True
    
    Args:
        input_shape: Input image shape (default: 224x224x3)
        vit_model_url: URL to ViT model on TensorFlow Hub
        
    Returns:
        Model that outputs feature embeddings
    """
    # Default ViT-B16 model from TensorFlow Hub
    if vit_model_url is None:
        vit_model_url = "https://tfhub.dev/google/ViT-B16/feature_extractor/1"
    
    inputs = tf.keras.Input(shape=input_shape)
    
    # Load ViT layer - trainable for fine-tuning
    vit_layer = hub.KerasLayer(
        vit_model_url,
        trainable=True,
        name='vit_b16'
    )
    
    # Pass through ViT
    features = vit_layer(inputs)
    
    # Create model
    model = tf.keras.Model(inputs=inputs, outputs=features, name='vit_branch')
    
    return model


def get_vit_config():
    """
    Get Vision Transformer configuration details.
    
    Returns:
        Dictionary with model configuration
    """
    return {
        'name': 'ViT-B16',
        'source': 'TensorFlow Hub',
        'url': 'https://tfhub.dev/google/ViT-B16/feature_extractor/1',
        'input_shape': (224, 224, 3),
        'patch_size': 16,
        'hidden_dim': 768,
        'num_heads': 12,
        'num_layers': 12,
        'output_features': 768,
        'trainable': True,
        'parameters': 86_000_000  # Approximate
    }


if __name__ == '__main__':
    # Test the branch
    print("Building Vision Transformer branch...")
    try:
        model = build_vit_branch()
        print(f"ViT model created successfully")
        print(f"Output shape: {model.output_shape}")
    except Exception as e:
        print(f"Note: Hub module requires internet connection: {e}")
