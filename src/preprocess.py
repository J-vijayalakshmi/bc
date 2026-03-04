"""
Image preprocessing module for breast cancer histopathology images.
Handles image loading, resizing, CLAHE enhancement, normalization, and augmentation.
"""

import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os


def apply_clahe(image):
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to enhance contrast.
    
    Args:
        image: Input image (RGB format)
        
    Returns:
        CLAHE enhanced image
    """
    # Convert RGB to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(lab[:, :, 0])
    
    # Merge channels and convert back to RGB
    lab[:, :, 0] = l_channel
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return enhanced


def normalize_image(image):
    """
    Normalize image to [0, 1] range.
    
    Args:
        image: Input image (uint8, 0-255 range)
        
    Returns:
        Normalized image (float32, 0-1 range)
    """
    return image.astype(np.float32) / 255.0


def preprocess_image(image_path, target_size=(224, 224)):
    """
    Complete preprocessing pipeline for a single image.
    
    Steps:
    1. Load image
    2. Resize to target size
    3. Apply CLAHE enhancement
    4. Normalize to [0, 1]
    
    Args:
        image_path: Path to the image file
        target_size: Target image dimensions (default: 224x224)
        
    Returns:
        Preprocessed image as numpy array
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize to target size
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_CUBIC)
    
    # Apply CLAHE enhancement
    image = apply_clahe(image)
    
    # Normalize to [0, 1]
    image = normalize_image(image)
    
    return image


def get_augmentation_generator(rotation_range=30, zoom_range=0.2):
    """
    Create ImageDataGenerator with strong augmentation for training.
    
    Augmentation parameters:
    - rotation_range: Rotation angle in degrees
    - horizontal_flip: Random horizontal flip
    - vertical_flip: Random vertical flip
    - zoom_range: Zoom range
    - brightness_range: Brightness adjustment
    
    Args:
        rotation_range: Rotation range in degrees (default: 30)
        zoom_range: Zoom range (default: 0.2)
        
    Returns:
        ImageDataGenerator object
    """
    return ImageDataGenerator(
        rotation_range=rotation_range,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=zoom_range,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )


def load_and_preprocess_batch(image_paths, target_size=(224, 224)):
    """
    Load and preprocess a batch of images.
    
    Args:
        image_paths: List of image file paths
        target_size: Target image dimensions
        
    Returns:
        Numpy array of preprocessed images
    """
    images = []
    for img_path in image_paths:
        img = preprocess_image(img_path, target_size)
        images.append(img)
    
    return np.array(images)


def load_datasets_from_directories(train_dir, test_dir, 
                                   image_size=(224, 224), 
                                   batch_size=32,
                                   val_split=0.2,
                                   seed=42):
    """
    Load training, validation, and test datasets from directories.
    
    Uses TensorFlow's image_dataset_from_directory for efficient loading.
    Splits training set into 80% training and 20% validation.
    
    Expected structure:
    train/
        benign/
        malignant/
    test/
        benign/
        malignant/
    
    Args:
        train_dir: Path to training directory
        test_dir: Path to test directory
        image_size: Target image size (default: 224x224)
        batch_size: Batch size (default: 32)
        val_split: Validation split ratio (default: 0.2)
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with train_ds, val_ds, test_ds
    """
    # Load training dataset with validation split
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode='binary',
        class_names=['benign', 'malignant']
    )
    
    # Load validation dataset
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode='binary',
        class_names=['benign', 'malignant']
    )
    
    # Load test dataset (no shuffling for fair evaluation)
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        test_dir,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
        label_mode='binary',
        class_names=['benign', 'malignant']
    )
    
    return {
        'train': train_ds,
        'val': val_ds,
        'test': test_ds
    }


def stratified_train_test_split(benign_dir, malignant_dir, 
                               train_ratio=0.8, val_ratio=0.1, 
                               random_state=42):
    """
    Create stratified train/validation/test split from BreaKHis directory structure.
    (Legacy function - use load_datasets_from_directories for new code)
    
    Args:
        benign_dir: Path to benign images directory
        malignant_dir: Path to malignant images directory
        train_ratio: Training set ratio (default: 0.8)
        val_ratio: Validation set ratio (default: 0.1)
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary with train, val, test indices and labels
    """
    np.random.seed(random_state)
    
    # Get all image paths
    benign_files = [os.path.join(benign_dir, f) 
                   for f in os.listdir(benign_dir) 
                   if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    malignant_files = [os.path.join(malignant_dir, f) 
                      for f in os.listdir(malignant_dir) 
                      if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    # Create labels
    benign_labels = [0] * len(benign_files)
    malignant_labels = [1] * len(malignant_files)
    
    # Combine
    all_files = benign_files + malignant_files
    all_labels = benign_labels + malignant_labels
    
    # Stratified split
    indices = np.arange(len(all_files))
    np.random.shuffle(indices)
    
    # Calculate split points
    n_train = int(len(all_files) * train_ratio)
    n_val = int(len(all_files) * val_ratio)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    return {
        'train': {'files': [all_files[i] for i in train_indices], 
                 'labels': [all_labels[i] for i in train_indices]},
        'val': {'files': [all_files[i] for i in val_indices], 
               'labels': [all_labels[i] for i in val_indices]},
        'test': {'files': [all_files[i] for i in test_indices], 
                'labels': [all_labels[i] for i in test_indices]}
    }
