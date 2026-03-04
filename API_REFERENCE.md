# 📚 API Reference - Breast Cancer Detection System

Complete API documentation for all modules in the hybrid cancer detection system.

---

## 📦 Module Overview

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `preprocess.py` | Image preprocessing | CLAHE, normalization, augmentation |
| `efficientnet_branch.py` | CNN feature extraction | Build EfficientNetB0 |
| `vit_branch.py` | Transformer feature extraction | Build ViT-B16 |
| `hybrid_model.py` | Feature fusion & classification | Hybrid model building |
| `train.py` | Training pipeline | Training, callbacks, evaluation |
| `evaluate.py` | Performance evaluation | Metrics, visualizations |
| `gradcam.py` | Explainability | Grad-CAM heatmaps |
| `utils.py` | Utility functions | Model loading, predictions |

---

## 🖼️ preprocess.py

Image preprocessing module with CLAHE enhancement and augmentation.

### `apply_clahe(image)`
Apply Contrast Limited Adaptive Histogram Equalization.
```python
from src.preprocess import apply_clahe
import cv2

image = cv2.imread('image.png')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
enhanced = apply_clahe(image)
```
**Args**:
- `image` (ndarray): RGB image
**Returns**:
- `ndarray`: CLAHE enhanced image

### `normalize_image(image)`
Normalize image to [0, 1] range.
```python
from src.preprocess import normalize_image

normalized = normalize_image(image)  # uint8 → float32 [0,1]
```
**Args**:
- `image` (ndarray): Image in uint8 format (0-255)
**Returns**:
- `ndarray`: Normalized float32 image [0, 1]

### `preprocess_image(image_path, target_size=(224, 224))`
Complete preprocessing pipeline.
```python
from src.preprocess import preprocess_image

image = preprocess_image('path/to/image.png', target_size=(224, 224))
# Returns: 224×224×3 preprocessed image
```
**Args**:
- `image_path` (str): Path to image file
- `target_size` (tuple): Target dimensions (default: 224×224)
**Returns**:
- `ndarray`: Preprocessed float32 image [0, 1]
**Raises**:
- `ValueError`: If image file cannot be loaded

### `load_and_preprocess_batch(image_paths, target_size=(224, 224))`
Load and preprocess multiple images.
```python
from src.preprocess import load_and_preprocess_batch

image_paths = ['img1.png', 'img2.png', 'img3.png']
batch = load_and_preprocess_batch(image_paths)
# Returns: (3, 224, 224, 3)
```
**Args**:
- `image_paths` (list): List of image file paths
- `target_size` (tuple): Target dimensions
**Returns**:
- `ndarray`: Batch of preprocessed images (N, 224, 224, 3)

### `get_augmentation_generator(rotation_range=30, zoom_range=0.2)`
Create data augmentation generator.
```python
from src.preprocess import get_augmentation_generator

augmentation = get_augmentation_generator(
    rotation_range=30,
    zoom_range=0.2
)
# Use with model.fit(augmentation.flow(...))
```
**Args**:
- `rotation_range` (int): Rotation degrees (default: 30)
- `zoom_range` (float): Zoom factor (default: 0.2)
**Returns**:
- `ImageDataGenerator`: Augmentation generator
**Features**:
- Horizontal & vertical flip
- Brightness adjustment [0.8, 1.2]
- Fill mode: nearest

### `stratified_train_test_split(benign_dir, malignant_dir, train_ratio=0.8, val_ratio=0.1)`
Create stratified train/validation/test split.
```python
from src.preprocess import stratified_train_test_split

split = stratified_train_test_split(
    benign_dir='data/BreaKHis_400X/benign',
    malignant_dir='data/BreaKHis_400X/malignant',
    train_ratio=0.8,
    val_ratio=0.1
)

X_train, y_train = split['train']['files'], split['train']['labels']
X_val, y_val = split['val']['files'], split['val']['labels']
X_test, y_test = split['test']['files'], split['test']['labels']
```
**Args**:
- `benign_dir` (str): Path to benign images
- `malignant_dir` (str): Path to malignant images
- `train_ratio` (float): Training fraction (default: 0.8)
- `val_ratio` (float): Validation fraction (default: 0.1)
- `random_state` (int): Random seed
**Returns**:
- `dict`: {'train': {...}, 'val': {...}, 'test': {...}} with 'files' and 'labels'

---

## 🧠 efficientnet_branch.py

EfficientNetB0-based feature extraction branch.

### `build_efficientnet_branch(input_shape=(224, 224, 3), freeze_percentage=0.7)`
Build EfficientNet feature extraction model.
```python
from src.efficientnet_branch import build_efficientnet_branch

model, base_model = build_efficientnet_branch(
    input_shape=(224, 224, 3),
    freeze_percentage=0.7
)

# model: (batch, 1280) feature output
# base_model: pre-trained EfficientNetB0
```
**Args**:
- `input_shape` (tuple): Input dimensions (default: 224×224×3)
- `freeze_percentage` (float): Fraction of layers to freeze (default: 0.7)
**Returns**:
- `tuple`: (feature_model, base_model)
**Details**:
- Freezes first 70% of layers
- Fine-tunes last 30%
- Output: 1280-dimensional feature vector

### `get_efficientnet_config()`
Get EfficientNet configuration.
```python
from src.efficientnet_branch import get_efficientnet_config

config = get_efficientnet_config()
print(config['output_features'])  # 1280
print(config['parameters'])       # 5_300_000
```
**Returns**:
- `dict`: Configuration details (name, weights, architecture info)

---

## 🔮 vit_branch.py

Vision Transformer feature extraction branch.

### `build_vit_branch(input_shape=(224, 224, 3), vit_model_url=None)`
Build Vision Transformer feature extraction model.
```python
from src.vit_branch import build_vit_branch

vit_model = build_vit_branch(
    input_shape=(224, 224, 3),
    vit_model_url='https://tfhub.dev/google/ViT-B16/feature_extractor/1'
)

# Returns: (batch, 768) feature output
```
**Args**:
- `input_shape` (tuple): Input dimensions (default: 224×224×3)
- `vit_model_url` (str): TensorFlow Hub model URL (optional)
**Returns**:
- `Model`: ViT feature extraction model
**Details**:
- Uses ViT-B16 from TensorFlow Hub
- Trainable for fine-tuning
- Output: 768-dimensional feature vector

### `get_vit_config()`
Get ViT configuration.
```python
from src.vit_branch import get_vit_config

config = get_vit_config()
print(config['num_heads'])        # 12
print(config['num_layers'])       # 12
print(config['output_features'])  # 768
```
**Returns**:
- `dict`: Configuration details (architecture info)

---

## 🎯 hybrid_model.py

Feature-level fusion of EfficientNet and ViT.

### `build_hybrid_model(input_shape=(224, 224, 3), efficientnet_freeze_pct=0.7, vit_model_url=None)`
Build complete hybrid model with feature fusion.
```python
from src.hybrid_model import build_hybrid_model, compile_hybrid_model

model, eff_model, vit_model = build_hybrid_model(
    input_shape=(224, 224, 3),
    efficientnet_freeze_pct=0.7
)

model = compile_hybrid_model(model, learning_rate=1e-4)
```
**Args**:
- `input_shape` (tuple): Input dimensions (default: 224×224×3)
- `efficientnet_freeze_pct` (float): EfficientNet freeze fraction
- `vit_model_url` (str): Optional ViT Hub URL
**Returns**:
- `tuple`: (hybrid_model, efficientnet_model, vit_model)
**Architecture**:
- Input → EfficientNet (1280) + ViT (768)
- Concatenate (2048)
- Dense(256) + ReLU + Dropout(0.5)
- Dense(128) + ReLU + Dropout(0.3)
- Dense(1) + Sigmoid

### `compile_hybrid_model(model, learning_rate=1e-4)`
Compile model for training.
```python
from src.hybrid_model import compile_hybrid_model

model = compile_hybrid_model(model, learning_rate=1e-4)
```
**Args**:
- `model` (Model): Uncompiled Keras model
- `learning_rate` (float): Adam learning rate (default: 1e-4)
**Returns**:
- `Model`: Compiled model
**Configuration**:
- Loss: binary_crossentropy
- Optimizer: Adam(lr)
- Metrics: accuracy, auc, precision, recall

### `get_hybrid_model_config()`
Get hybrid model configuration.
```python
from src.hybrid_model import get_hybrid_model_config

config = get_hybrid_model_config()
print(config['total_parameters'])  # 91_300_000
print(config['fusion_dim'])        # 2048
```
**Returns**:
- `dict`: Complete configuration

### `print_model_summary(model, efficientnet_model, vit_model)`
Print detailed model architecture.
```python
from src.hybrid_model import print_model_summary

print_model_summary(model, eff_model, vit_model)
```
**Args**:
- `model` (Model): Hybrid model
- `efficientnet_model` (Model): EfficientNet branch
- `vit_model` (Model): ViT branch

---

## 🎓 train.py

Training pipeline with callbacks and monitoring.

### `create_callbacks(model_save_path='models/hybrid_400x_model.h5')`
Create training callbacks.
```python
from src.train import create_callbacks

callbacks = create_callbacks('models/hybrid_400x_model.h5')
# Returns: [EarlyStopping, ReduceLROnPlateau, ModelCheckpoint]
```
**Args**:
- `model_save_path` (str): Path to save best model
**Returns**:
- `list`: Keras callback objects
**Callbacks**:
- EarlyStopping: patience=8
- ReduceLROnPlateau: factor=0.5, patience=4
- ModelCheckpoint: save_best_only=True

### `train_hybrid_model(model, train_data, val_data, epochs=50, batch_size=16, model_save_path=...)`
Train the hybrid model.
```python
from src.train import train_hybrid_model

history = train_hybrid_model(
    model=model,
    train_data=(X_train, y_train),
    val_data=(X_val, y_val),
    epochs=50,
    batch_size=16,
    model_save_path='models/hybrid_400x_model.h5'
)

# Access training history
print(history.history['accuracy'])
print(history.history['val_loss'])
```
**Args**:
- `model` (Model): Compiled Keras model
- `train_data` (tuple): (X_train, y_train)
- `val_data` (tuple): (X_val, y_val)
- `epochs` (int): Maximum epochs (default: 50)
- `batch_size` (int): Batch size (default: 16)
- `model_save_path` (str): Path to save best model
- `verbose` (int): Log verbosity (0, 1, 2)
**Returns**:
- `History`: Training history object

### `evaluate_model(model, X_test, y_test, batch_size=32)`
Evaluate model on test set.
```python
from src.train import evaluate_model

results = evaluate_model(model, X_test, y_test)

print(results['accuracy'])        # 0.978
print(results['f1_score'])        # 0.9745
print(results['confusion_matrix']) # [[375, 37], [25, 363]]
```
**Args**:
- `model` (Model): Trained model
- `X_test` (ndarray): Test images
- `y_test` (ndarray): Test labels
- `batch_size` (int): Evaluation batch size
**Returns**:
- `dict`: Metrics {accuracy, auc, f1_score, precision, recall, specificity, confusion_matrix, y_pred, y_pred_proba}

### `print_training_summary(history)`
Print training summary.
```python
from src.train import print_training_summary

print_training_summary(history)
```
**Args**:
- `history` (History): Training history object

---

## 📊 evaluate.py

Model evaluation and visualization.

### `generate_confusion_matrix_plot(y_true, y_pred, save_path=None)`
Generate confusion matrix plot.
```python
from src.evaluate import generate_confusion_matrix_plot

cm = generate_confusion_matrix_plot(y_test, y_pred, save_path='results/cm.png')
```
**Args**:
- `y_true` (array): True labels
- `y_pred` (array): Predicted labels
- `save_path` (str): Path to save figure (optional)
**Returns**:
- `ndarray`: Confusion matrix

### `generate_roc_curve(y_true, y_pred_proba, save_path=None)`
Generate ROC curve plot.
```python
from src.evaluate import generate_roc_curve

roc_data = generate_roc_curve(y_test, y_pred_proba, save_path='results/roc.png')
print(roc_data['auc'])  # 0.978
```
**Args**:
- `y_true` (array): True labels
- `y_pred_proba` (array): Predicted probabilities [0, 1]
- `save_path` (str): Path to save figure (optional)
**Returns**:
- `dict`: {'fpr': ..., 'tpr': ..., 'auc': ...}

### `generate_precision_recall_curve(y_true, y_pred_proba, save_path=None)`
Generate Precision-Recall curve.
```python
from src.evaluate import generate_precision_recall_curve

pr_data = generate_precision_recall_curve(y_test, y_pred_proba)
print(pr_data['ap'])  # 0.965
```
**Args**:
- `y_true` (array): True labels
- `y_pred_proba` (array): Predicted probabilities
- `save_path` (str): Path to save figure (optional)
**Returns**:
- `dict`: {'precision': ..., 'recall': ..., 'ap': ...}

### `plot_training_history(history, save_path=None)`
Plot training loss and accuracy.
```python
from src.evaluate import plot_training_history

fig = plot_training_history(history, save_path='results/history.png')
```
**Args**:
- `history` (History): Training history
- `save_path` (str): Path to save figure (optional)
**Returns**:
- `Figure`: Matplotlib figure

---

## 🎨 gradcam.py

Explainability through Grad-CAM visualization.

### `class GradCAM`
Gradient-weighted Class Activation Mapping.
```python
from src.gradcam import GradCAM

grad_cam = GradCAM(efficientnet_model, layer_name='top_activation')
heatmap = grad_cam.compute_gradcam(image_array, pred_index=1)
```
**Methods**:
- `__init__(model, layer_name)`: Initialize with model and layer
- `compute_gradcam(img_array, pred_index)`: Compute heatmap

### `generate_efficientnet_gradcam(efficientnet_model, img_array)`
Generate Grad-CAM from EfficientNet.
```python
from src.gradcam import generate_efficientnet_gradcam

heatmap = generate_efficientnet_gradcam(eff_model, image)
# Returns: (224, 224) heatmap [0, 1]
```
**Args**:
- `efficientnet_model` (Model): EfficientNet branch
- `img_array` (ndarray): Preprocessed image
**Returns**:
- `ndarray`: Heatmap (224, 224)

### `overlay_gradcam_on_image(original_img, heatmap, alpha=0.4)`
Overlay heatmap on original image (RED for malignancy).
```python
from src.gradcam import overlay_gradcam_on_image

overlay = overlay_gradcam_on_image(original_img, heatmap, alpha=0.4)
```
**Args**:
- `original_img` (ndarray): Original image [0, 1]
- `heatmap` (ndarray): Grad-CAM heatmap [0, 1]
- `alpha` (float): Overlay transparency (default: 0.4)
**Returns**:
- `ndarray`: Overlay image [0, 1]

### `get_gradcam_analysis(image, model, efficientnet_model, prediction_prob)`
Complete Grad-CAM analysis.
```python
from src.gradcam import get_gradcam_analysis

analysis = get_gradcam_analysis(
    image=preprocessed_image,
    model=hybrid_model,
    efficientnet_model=eff_model,
    prediction_prob=0.87
)

print(analysis['is_malignant'])     # True
print(analysis['explanation'])      # "High-intensity RED regions..."
plt.imshow(analysis['visualization'])
```
**Args**:
- `image` (ndarray): Preprocessed image
- `model` (Model): Hybrid model
- `efficientnet_model` (Model): EfficientNet branch
- `prediction_prob` (float): Model prediction [0, 1]
**Returns**:
- `dict`: {heatmap, visualization, is_malignant, confidence, explanation}

---

## 🛠️ utils.py

Utility functions for model deployment.

### `load_hybrid_model(model_path='models/hybrid_400x_model.h5')`
Load trained model from disk.
```python
from src.utils import load_hybrid_model

model = load_hybrid_model('models/hybrid_400x_model.h5')
```
**Args**:
- `model_path` (str): Path to saved .h5 model
**Returns**:
- `Model`: Loaded Keras model
**Raises**:
- `FileNotFoundError`: If model file doesn't exist

### `predict_malignancy(model, image_array, threshold=0.5)`
Make prediction on single image.
```python
from src.utils import predict_malignancy

result = predict_malignancy(model, preprocessed_image, threshold=0.5)

print(result['probability'])    # 0.87
print(result['class'])          # "Malignant"
print(result['confidence'])     # 0.87
print(result['malignant_prob']) # 0.87
print(result['benign_prob'])    # 0.13
```
**Args**:
- `model` (Model): Trained hybrid model
- `image_array` (ndarray): Preprocessed image (224, 224, 3) [0, 1]
- `threshold` (float): Classification threshold (default: 0.5)
**Returns**:
- `dict`: {probability, is_malignant, confidence, class, benign_prob, malignant_prob}

### `get_risk_level(malignancy_probability)`
Assess risk level from probability.
```python
from src.utils import get_risk_level

risk = get_risk_level(0.87)

print(risk['level'])       # "HIGH RISK"
print(risk['color'])       # "red"
print(risk['advice'])      # "Immediate medical consultation recommended"
```
**Args**:
- `malignancy_probability` (float): Probability [0, 1]
**Returns**:
- `dict`: {level, probability, color, advice}
**Risk Levels**:
- ≥ 85%: HIGH RISK (red)
- 60-85%: MODERATE RISK (orange)
- < 60%: LOW RISK (green)

### `get_model_info()`
Get comprehensive model information.
```python
from src.utils import get_model_info

info = get_model_info()
print(info['name'])        # "Hybrid EfficientNet + ViT..."
print(info['version'])     # "1.0"
print(info['branches'])    # {cnn: {...}, transformer: {...}}
```
**Returns**:
- `dict`: Complete model configuration

### `get_dataset_statistics()`
Get BreaKHis dataset information.
```python
from src.utils import get_dataset_statistics

stats = get_dataset_statistics()
print(stats['dataset_name'])  # "BreaKHis"
print(stats['magnification_used'])  # "400X only"
```
**Returns**:
- `dict`: Dataset configuration and statistics

---

## 📝 Usage Examples

### Complete Training Pipeline
```python
from src.preprocess import (
    stratified_train_test_split,
    load_and_preprocess_batch
)
from src.hybrid_model import build_hybrid_model, compile_hybrid_model
from src.train import train_hybrid_model, evaluate_model

# 1. Load and split data
split = stratified_train_test_split('benign/', 'malignant/')
X_train = load_and_preprocess_batch(split['train']['files'])
y_train = np.array(split['train']['labels'])

# 2. Build model
model, eff, vit = build_hybrid_model()
model = compile_hybrid_model(model)

# 3. Train
history = train_hybrid_model(model, (X_train, y_train), ...)

# 4. Evaluate
results = evaluate_model(model, X_test, y_test)
print(f"Accuracy: {results['accuracy']:.1%}")
```

### Image Analysis with Grad-CAM
```python
from src.preprocess import preprocess_image
from src.utils import load_hybrid_model, predict_malignancy
from src.gradcam import get_gradcam_analysis

# Load model
model = load_hybrid_model()

# Preprocess image
image = preprocess_image('biopsy.png')

# Predict
pred = predict_malignancy(model, image)

# Explain
analysis = get_gradcam_analysis(image, model, eff_model, pred['probability'])

print(f"Prediction: {pred['class']} ({pred['probability']:.1%})")
print(f"Risk Level: {analysis['is_malignant']}")  # True = Malignant
```

---

**API Version**: 1.0
**Last Updated**: 2024
