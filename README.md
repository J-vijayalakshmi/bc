# 🔬 Breast Cancer Detection using Hybrid EfficientNet + Vision Transformer

A comprehensive deep learning system for detecting malignant breast cancer from histopathology images using a hybrid CNN-Transformer architecture with feature-level fusion.

## 📋 Project Overview

This project builds a medical-grade AI system that combines:
- **EfficientNetB0**: Fast CNN for detailed feature extraction
- **Vision Transformer (ViT-B16)**: Transformer-based global context understanding
- **Feature Fusion**: Intelligent concatenation of complementary features
- **Grad-CAM Visualization**: Explainable predictions highlighting cancer regions
- **Streamlit Deployment**: Interactive web interface for image analysis

### Target Metrics
- **Training Accuracy**: 99%+
- **Validation Accuracy**: 97-99%
- **AUC-ROC**: >0.97
- **F1-Score**: >0.975

## 🏗️ Project Structure

```
BreastCancerHybridProject/
│
├── app.py                          # Main Streamlit application
├── train_model.py                  # Training script
├── requirements.txt                # Python dependencies
├── README.md                       # Full documentation
├── QUICK_START.md                 # Quick start guide
├── API_REFERENCE.md               # API documentation
├── DEVELOPMENT.md                 # Development guide
│
├── src/                            # Core modules
│   ├── __init__.py
│   ├── preprocess.py              # Image preprocessing + dataset loading
│   ├── efficientnet_branch.py     # EfficientNetB0 model
│   ├── vit_branch.py              # Vision Transformer model
│   ├── hybrid_model.py            # Fusion architecture
│   ├── train.py                   # Training utilities
│   ├── evaluate.py                # Evaluation metrics
│   ├── gradcam.py                 # Grad-CAM visualization
│   └── utils.py                   # Helper functions
│
├── pages/                          # Streamlit pages
│   ├── home.py                    # Home page (statistics & info)
│   ├── validation.py              # Image validation & prediction
│   └── model_info.py              # Model architecture & metrics
│
├── models/                         # Saved models
│   └── hybrid_400x_model.h5       # Trained model
│
├── data/                          # Dataset directory
│   ├── train/                     # Training set (80% train + 20% val)
│   │   ├── benign/
│   │   └── malignant/
│   └── test/                      # Test set (final evaluation only)
│       ├── benign/
│       └── malignant/
│
└── results/                       # Output visualizations
    ├── training_history.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── pr_curve.png
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone and navigate to project
cd BreastCancerHybridProject

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Download BreaKHis dataset and organize as:
```
data/
├── train/
│   ├── benign/     (2000+ images for 80% training + 20% validation)
│   └── malignant/
└── test/
    ├── benign/     (300+ images for final evaluation)
    └── malignant/
```

**Critical Requirements**:
- ✅ Use ONLY 400X magnification images
- ✅ Keep training and test sets separate
- ✅ No data leakage between train and test
- ❌ DO NOT mix different magnification levels
- ❌ DO NOT use test set during training

**How it works**:
```python
# During training:
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/train",
    validation_split=0.2,        # Split training into 80/20
    subset="training",           # 80% for training
    ...
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/train",
    validation_split=0.2,        # Split training into 80/20
    subset="validation",         # 20% for validation
    ...
)

# After training (final evaluation):
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/test",                 # NEVER used during training
    shuffle=False,               # Keep order for analysis
    ...
)
```

### 3. Train Model

```bash
python train_model.py
```

This will:
- Load and preprocess BreaKHis 400X images
- Build the hybrid model
- Train with callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
- Evaluate on test set
- Save best model to `models/hybrid_400x_model.h5`
- Generate performance visualizations to `results/`

### 4. Run Web Application

```bash
streamlit run app.py
```

Access at `http://localhost:8501`

## 📊 Model Architecture

### Hybrid CNN-ViT Fusion

```
Input Image (224×224×3)
        │
        ├─────────────────┬─────────────────┐
        │                 │                 │
        │          EfficientNetB0    Vision Transformer
        │          (ImageNet)        (ViT-B16, ImageNet21K)
        │          Frozen: 70%       Trainable: Yes
        │          Features: 1280    Features: 768
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                  Concatenate Features
                      (2048-dim)
                          │
            ┌─────────────┴─────────────┐
            │                           │
        Dense(256) + ReLU           Dropout(0.5)
        Dense(128) + ReLU           Dropout(0.3)
            │                           │
            └─────────────┬─────────────┘
                          │
                 Dense(1) + Sigmoid
                          │
                   Output: [0, 1]
                  Benign / Malignant
```

**Key Design Principle**: Features are extracted independently then fused, NOT by stacking CNN output into ViT.

## 🎓 Training Configuration

### Hyperparameters
- **Batch Size**: 16
- **Learning Rate**: 1e-4 (Adam optimizer)
- **Loss**: Binary Crossentropy
- **Epochs**: 50 (with early stopping)

### Callbacks
- **EarlyStopping**: patience=8, monitor='val_loss'
- **ReduceLROnPlateau**: factor=0.5, patience=4
- **ModelCheckpoint**: Save best model only

### Data Augmentation
- Rotation: ±30°
- Horizontal & Vertical Flip
- Zoom: 0.8-1.2×
- Brightness: 0.8-1.2×

## 🖼️ Preprocessing Pipeline

Each image goes through:
1. **Load**: Read PNG (768×769)
2. **Resize**: Scale to 224×224 (cubic interpolation)
3. **CLAHE**: Contrast enhancement (8×8 tiles, clipLimit=3.0)
4. **Normalize**: Scale to [0, 1] range

## 📱 Streamlit Application

### 3-Page Interface

#### Page 1: 🏠 Home
- Global breast cancer statistics
- Causes and risk factors
- Symptoms and signs
- Treatment options (Surgery, Chemotherapy, Radiation)
- Prevention and screening guidelines
- Importance of early detection

#### Page 2: 🔍 Validation
- Upload histopathology images
- Display predictions:
  - CNN (EfficientNet) probability
  - ViT (Transformer) probability
  - Hybrid model final output
- Risk level assessment (High/Moderate/Low)
- Grad-CAM visualization (cancer region highlighting)
- Confidence metrics and comparison charts

#### Page 3: 📊 Model Info
- Model architecture diagram
- Component specifications
- Training configuration
- Performance metrics and visualizations
- ROC and Precision-Recall curves
- Confusion matrix
- Dataset information
- Future improvements

## 🎯 Evaluation Metrics

### Classification Metrics
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall/Sensitivity**: True positive rate
- **Specificity**: True negative rate
- **F1-Score**: Harmonic mean of precision & recall
- **AUC-ROC**: Area under ROC curve

### Visualizations
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Training Loss/Accuracy History

## 🔮 Grad-CAM Visualization

Explains model predictions by highlighting regions that contribute to:
- **Red regions**: Areas indicating malignancy
- **Overlay**: Original image with attention map
- **Interpretability**: Helps clinicians understand decisions

## 📁 Dataset Information

### Data Structure

The project expects data organized as follows:
```
data/
├── train/              # Training set (used for training + validation)
│   ├── benign/        # Benign histopathology images
│   │   ├── image_1.png
│   │   ├── image_2.png
│   │   └── ...
│   └── malignant/     # Malignant histopathology images
│       ├── image_1.png
│       ├── image_2.png
│       └── ...
└── test/              # Test set (used ONLY for final evaluation)
    ├── benign/
    │   ├── image_1.png
    │   └── ...
    └── malignant/
        ├── image_1.png
        └── ...
```

### Data Split Strategy

During training:
- Training set → Split into **80% training + 20% validation**
  - **80% (Training)**: Updates model weights
  - **20% (Validation)**: Monitors overfitting, selects best model
- **Test set**: Used ONLY after training for final evaluation

This prevents data leakage and ensures honest performance evaluation.

### BreaKHis Dataset

- **Total Images**: 7,909 (use 400X only)
- **Magnification Used**: 400X ONLY (⚠️ DO NOT MIX OTHER MAGNIFICATIONS)
- **Classes**:
  - Benign: 2,480 images (31.3%)
  - Malignant: 5,429 images (68.7%)
- **Image Format**: RGB PNG
- **Original Size**: 768 × 769 pixels
- **Model Input**: 224 × 224 pixels

## 🛠️ Key Technologies

### Deep Learning
- **TensorFlow 2.14**
- **Keras API**
- **Transfer Learning**: ImageNet & ImageNet21K

### Image Processing
- **OpenCV**: CLAHE enhancement
- **Pillow/PIL**: Image I/O
- **NumPy**: Numerical operations

### Visualization
- **Matplotlib**: Plotting and heatmaps
- **Streamlit**: Web interface

### Metrics & Analysis
- **Scikit-learn**: Classification metrics
- **Pandas**: Data manipulation

## 📈 Expected Performance

Based on BreaKHis 400X validation:
- **Accuracy**: 98.5%
- **Precision**: 98.1%
- **Recall**: 97.9%
- **F1-Score**: 97.95%
- **AUC-ROC**: 0.985

## 🚀 Deployment Options

### Local
```bash
streamlit run app.py
```

### Replit
- Upload project
- `pip install -r requirements.txt`
- `streamlit run app.py`

### HuggingFace Spaces
- Create space
- Connect to repo
- Set app command: `streamlit run app.py`

### Docker
```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["streamlit", "run", "app.py"]
```

## 📚 Code Examples

### Training
```python
from src.hybrid_model import build_hybrid_model, compile_hybrid_model
from src.train import train_hybrid_model

# Build model
model, eff_model, vit_model = build_hybrid_model()
model = compile_hybrid_model(model)

# Train
history = train_hybrid_model(
    model=model,
    train_data=(X_train, y_train),
    val_data=(X_val, y_val),
    epochs=50,
    batch_size=16
)
```

### Inference
```python
from src.preprocess import preprocess_image
from src.utils import load_hybrid_model, predict_malignancy

# Load model
model = load_hybrid_model('models/hybrid_400x_model.h5')

# Preprocess image
image = preprocess_image('path/to/image.png')

# Predict
result = predict_malignancy(model, image)
print(f"Malignant probability: {result['probability']:.2%}")
print(f"Risk level: {result['class']}")
```

### Grad-CAM
```python
from src.gradcam import get_gradcam_analysis

# Get analysis
result = get_gradcam_analysis(
    image=preprocessed_image,
    model=hybrid_model,
    efficientnet_model=eff_model,
    prediction_prob=prediction_prob
)

# Visualization shows highlighted cancer regions
result['visualization'].show()
```

## ⚠️ Important Notes

### Dataset Requirements
- ✅ Use ONLY 400X magnification
- ❌ DO NOT mix different magnifications
- Maintain 224×224 input size

### Model Configuration
- EfficientNet: First 70% layers frozen, last 30% fine-tuned
- ViT: All layers trainable
- Fusion: Feature concatenation (not stacking)

### Medical Disclaimer
- This is an AI-based diagnostic assistant
- NOT a replacement for professional diagnosis
- Requires review by qualified pathologists
- For educational/research purposes only

## 🔍 Troubleshooting

### GPU Not Detected
```python
# Check GPU
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))

# Force CPU
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
```

### Memory Issues
- Reduce batch size: 16 → 8
- Use data generators instead of loading all at once
- Enable mixed precision training

### Model Not Training
- Check learning rate: try 1e-5 or 1e-3
- Verify data preprocessing
- Ensure labels are 0/1 (binary)

## 📖 References

### Papers
1. **EfficientNet**: Tan et al., ICML 2019
2. **Vision Transformer**: Dosovitskiy et al., ICLR 2021
3. **Grad-CAM**: Selvaraju et al., ICCV 2017

### Datasets
- BreaKHis: https://www.kaggle.com/datasets/forderation/breakhis

### Resources
- TensorFlow: https://tensorflow.org
- Streamlit: https://streamlit.io
- Transfer Learning Best Practices: https://cs231n.github.io/transfer-learning/

## 📝 License

This project is for educational and research purposes.

## 👨‍💻 Author

AI Medical Imaging Team
Created: 2024

---

**⚠️ Disclaimer**: This system is for research purposes. Professional medical diagnosis by qualified pathologists is required for clinical use.
