"""
Grad-CAM visualization module for highlighting malignant regions in histopathology images.
Generates heatmaps showing where the model focuses for cancer detection.
"""

import tensorflow as tf
import numpy as np
import cv2
from matplotlib import cm
import matplotlib.pyplot as plt


class GradCAM:
    """
    Class for generating Grad-CAM (Gradient-weighted Class Activation Mapping) visualizations.
    Highlights the regions that contribute most to the malignancy prediction.
    """
    
    def __init__(self, model, layer_name):
        """
        Initialize Grad-CAM with a model and target layer.
        
        Args:
            model: Keras/TensorFlow model (or submodel)
            layer_name: Name of the layer to use for CAM computation
        """
        self.model = model
        self.layer_name = layer_name
        self.grad_model = tf.keras.models.Model(
            [model.inputs],
            [model.get_layer(layer_name).output, model.output]
        )
    
    def compute_gradcam(self, img_array, pred_index=0):
        """
        Compute Grad-CAM heatmap for an image.
        
        Args:
            img_array: Input image array (224x224x3, normalized 0-1)
            pred_index: Class index (0 for benign, 1 for malignant)
            
        Returns:
            Heatmap array (224x224)
        """
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(
                tf.expand_dims(img_array, axis=0)
            )
            loss = predictions[:, pred_index]
        
        output = conv_outputs[0]
        grads = tape.gradient(loss, conv_outputs)[0]
        
        # Compute channel-wise gradients
        weights = tf.reduce_mean(grads, axis=(0, 1))
        cam = tf.reduce_sum(tf.multiply(output, weights), axis=-1)
        
        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-7)
        
        return cam.numpy()


def generate_efficientnet_gradcam(efficientnet_model, img_array):
    """
    Generate Grad-CAM from EfficientNet branch (last conv layer).
    
    Args:
        efficientnet_model: EfficientNet branch model
        img_array: Input image (224x224x3)
        
    Returns:
        Heatmap array
    """
    # EfficientNetB0 last conv layer
    grad_model = tf.keras.models.Model(
        [efficientnet_model.inputs],
        [efficientnet_model.layers[-2].output, efficientnet_model.output]
    )
    
    with tf.GradientTape() as tape:
        last_conv_output, predictions = grad_model(
            tf.expand_dims(img_array, axis=0)
        )
        loss = predictions[0]
    
    grads = tape.gradient(loss, last_conv_output)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.reduce_sum(last_conv_output[0] * weights, axis=-1)
    cam = np.maximum(cam, 0) / (np.max(cam) + 1e-7)
    
    return cam


def overlay_gradcam_on_image(original_img, heatmap, alpha=0.4, colormap='jet'):
    """
    Overlay Grad-CAM heatmap on the original image with RED color for malignant regions.
    
    Args:
        original_img: Original image (224x224x3, normalized 0-1)
        heatmap: Grad-CAM heatmap (224x224)
        alpha: Overlay transparency (0-1)
        colormap: Matplotlib colormap (default: 'jet')
        
    Returns:
        Overlay image (224x224x3, values 0-1)
    """
    # Ensure original_img is in 0-1 range
    if original_img.max() > 1:
        original_img = original_img / 255.0
    
    # Convert heatmap to 0-255 range
    heatmap_normalized = np.uint8(255 * heatmap)
    
    # Apply color map
    heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    heatmap_colored = heatmap_colored.astype(np.float32) / 255.0
    
    # For malignant regions (high heatmap values), emphasize RED
    red_overlay = np.zeros_like(original_img)
    red_overlay[:, :, 0] = heatmap  # Red channel
    
    # Create final overlay
    overlay = original_img.copy()
    overlay = overlay * (1 - alpha * heatmap[:, :, np.newaxis])
    overlay = overlay + alpha * red_overlay
    
    return np.clip(overlay, 0, 1)


def create_gradcam_visualization(original_img, heatmap, prediction_prob,
                                is_malignant=True):
    """
    Create a complete visualization with original and heatmap overlay.
    
    Args:
        original_img: Original image (224x224x3)
        heatmap: Grad-CAM heatmap
        prediction_prob: Malignancy prediction probability (0-1)
        is_malignant: Whether prediction is malignant (>0.5)
        
    Returns:
        Figure with side-by-side visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    if original_img.max() > 1:
        original_img_display = original_img / 255.0
    else:
        original_img_display = original_img
    
    axes[0].imshow(original_img_display)
    axes[0].set_title('Original Histopathology Image', fontweight='bold')
    axes[0].axis('off')
    
    # Overlay image
    overlay = overlay_gradcam_on_image(original_img_display, heatmap)
    axes[1].imshow(overlay)
    
    if is_malignant:
        title = f'Cancer Region Highlighting\n(Malignancy: {prediction_prob*100:.1f}%)'
        axes[1].set_title(title, fontweight='bold', color='red')
    else:
        title = f'Model Focus\n(Benign: {(1-prediction_prob)*100:.1f}%)'
        axes[1].set_title(title, fontweight='bold', color='green')
    
    axes[1].axis('off')
    
    plt.tight_layout()
    
    return fig


def get_gradcam_analysis(image, model, efficientnet_model, 
                         prediction_prob, threshold=0.5):
    """
    Generate complete Grad-CAM analysis for an image.
    
    Args:
        image: Input image (224x224x3, normalized 0-1)
        model: Full hybrid model
        efficientnet_model: EfficientNet branch
        prediction_prob: Model prediction probability
        threshold: Classification threshold (default: 0.5)
        
    Returns:
        Dictionary with analysis results
    """
    # Determine if malignant
    is_malignant = prediction_prob > threshold
    
    # Generate Grad-CAM
    heatmap = generate_efficientnet_gradcam(efficientnet_model, image)
    
    # Create visualization
    visualization = create_gradcam_visualization(
        image, heatmap, prediction_prob,
        is_malignant=is_malignant
    )
    
    return {
        'heatmap': heatmap,
        'visualization': visualization,
        'is_malignant': is_malignant,
        'confidence': prediction_prob,
        'explanation': (
            f"High-intensity RED regions indicate areas contributing to "
            f"malignancy prediction. Confidence: {prediction_prob*100:.1f}%"
        )
    }


if __name__ == '__main__':
    print("Grad-CAM visualization module loaded successfully")
