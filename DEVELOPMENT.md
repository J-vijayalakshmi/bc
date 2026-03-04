# 🔧 Development Guide

Guide to extending and customizing the Breast Cancer Detection System.

---

## 📁 Adding New Features

### Adding a New Model Branch

1. **Create new file** `src/new_branch.py`:
```python
import tensorflow as tf
from tensorflow.keras.layers import Input, GlobalAveragePooling2D
from tensorflow.keras.models import Model

def build_new_branch(input_shape=(224, 224, 3)):
    """Build your custom feature extraction branch."""
    inputs = tf.keras.Input(shape=input_shape)
    
    # Your architecture here
    x = tf.keras.layers.Dense(512, activation='relu')(inputs)
    features = GlobalAveragePooling2D()(x)
    
    model = Model(inputs=inputs, outputs=features, name='new_branch')
    return model
```

2. **Integrate into hybrid model** `src/hybrid_model.py`:
```python
from .new_branch import build_new_branch

def build_hybrid_model(...):
    # ... existing code ...
    
    # Add new branch
    new_branch = build_new_branch(input_shape=input_shape)
    new_features = new_branch(image_input)
    
    # Update fusion
    fused_features = Concatenate(name='feature_fusion')(
        [efficientnet_features, vit_features, new_features]
    )
    
    # ... rest of code ...
```

3. **Update configuration**:
```python
def get_hybrid_model_config():
    config['branches'] = ['EfficientNetB0', 'ViT-B16', 'NewBranch']
    config['fusion_dim'] = 2048 + new_dim  # Update fusion dimension
    return config
```

### Adding New Evaluation Metrics

**File**: `src/evaluate.py`

```python
from sklearn.metrics import cohen_kappa_score

def calculate_cohens_kappa(y_true, y_pred):
    """Calculate Cohen's Kappa coefficient."""
    kappa = cohen_kappa_score(y_true, y_pred)
    return kappa

def generate_additional_metrics(y_true, y_pred, y_pred_proba):
    """Generate additional evaluation metrics."""
    metrics = {
        'cohens_kappa': cohen_kappa_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'matthews_cc': matthews_corrcoef(y_true, y_pred)
    }
    return metrics
```

### Adding New Visualization

**File**: `src/evaluate.py`

```python
def plot_feature_importance(model, layer_name, X_sample):
    """Visualize feature importance from intermediate layers."""
    intermediate_layer_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=model.get_layer(layer_name).output
    )
    
    features = intermediate_layer_model.predict(X_sample)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(features.shape[1]), np.mean(features, axis=0))
    ax.set_title(f'Feature Importance - {layer_name}')
    plt.tight_layout()
    
    return fig
```

---

## 🔄 Modifying Training

### Custom Learning Rate Schedule

**File**: `src/train.py`

```python
def create_custom_lr_schedule():
    """Create custom learning rate schedule."""
    def lr_schedule(epoch):
        if epoch < 10:
            return 1e-4
        elif epoch < 30:
            return 5e-5
        else:
            return 1e-5
    
    return tf.keras.callbacks.LearningRateScheduler(lr_schedule)

# Update create_callbacks function
def create_callbacks(model_save_path='models/hybrid_400x_model.h5'):
    callbacks = [
        # ... existing callbacks ...
        create_custom_lr_schedule()  # Add new scheduler
    ]
    return callbacks
```

### Custom Augmentation

**File**: `src/preprocess.py`

```python
def get_advanced_augmentation():
    """Create advanced augmentation with additional techniques."""
    return ImageDataGenerator(
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='reflect'
    )
```

### Multi-GPU Training

**File**: `train_model.py`

```python
import tensorflow as tf

# Enable multi-GPU
strategy = tf.distribute.MirroredStrategy()

with strategy.scope():
    hybrid_model, eff_model, vit_model = build_hybrid_model()
    hybrid_model = compile_hybrid_model(hybrid_model)

# Rest of training code...
```

---

## 🎨 Customizing Streamlit

### Adding a New Page

1. **Create file** `pages/new_page.py`:
```python
import streamlit as st

def show_new_page():
    """Display new page content."""
    st.title("New Page Title")
    st.write("Your content here")

if __name__ == "__main__":
    show_new_page()
```

2. **Update** `app.py`:
```python
# In sidebar navigation logic
elif page == "🆕 New Page":
    from pages.new_page import show_new_page
    show_new_page()

# In sidebar radio options
page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Home", "🔍 Validation", "📊 Model Info", "🆕 New Page"]  # Add new option
)
```

### Adding Caching

```python
import streamlit as st

@st.cache_resource
def load_model_once():
    """Load model once and cache it."""
    from src.utils import load_hybrid_model
    return load_hybrid_model('models/hybrid_400x_model.h5')

# Usage
model = load_model_once()
```

### Custom Styling

**File**: `app.py`

```python
st.markdown("""
    <style>
    .custom-metric {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #FF6B6B;
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown(
    '<div class="custom-metric">Custom styled content</div>',
    unsafe_allow_html=True
)
```

---

## 🧪 Testing & Debugging

### Unit Tests

**File**: `tests/test_preprocess.py`

```python
import unittest
import numpy as np
from src.preprocess import normalize_image

class TestPreprocessing(unittest.TestCase):
    def test_normalize_image(self):
        """Test image normalization."""
        img = np.array([[0, 128], [255, 64]], dtype=np.uint8)
        normalized = normalize_image(img)
        
        self.assertTrue(np.all(normalized >= 0))
        self.assertTrue(np.all(normalized <= 1))
        self.assertEqual(normalized.dtype, np.float32)

if __name__ == '__main__':
    unittest.main()
```

### Running Tests

```bash
python -m unittest tests/test_preprocess.py
pytest tests/
```

### Debugging Model

```python
import tensorflow as tf

# Print model architecture
model.summary()

# Get intermediate layer outputs
intermediate_layer_model = tf.keras.models.Model(
    inputs=model.input,
    outputs=[model.layers[i].output for i in [10, 20, 30]]
)

# Debug layer outputs
outputs = intermediate_layer_model.predict(sample_image)
for i, out in enumerate(outputs):
    print(f"Layer {i}: {out.shape}")
```

---

## 📦 Packaging & Distribution

### Create Package Installer

**File**: `setup.py`

```python
from setuptools import setup, find_packages

setup(
    name='breast-cancer-detector',
    version='1.0.0',
    description='Hybrid EfficientNet + ViT breast cancer detector',
    author='AI Medical Imaging',
    packages=find_packages(),
    install_requires=[
        'tensorflow>=2.14.0',
        'tensorflow-hub>=0.15.0',
        'opencv-python>=4.8.0',
        'streamlit>=1.30.0',
        'numpy>=1.24.0',
        'scikit-learn>=1.3.0',
        'matplotlib>=3.8.0',
    ],
    python_requires='>=3.8',
)
```

### Build Package

```bash
python setup.py sdist bdist_wheel
pip install dist/breast_cancer_detector-1.0.0-py3-none-any.whl
```

---

## 🔌 Integration with External Services

### REST API with Flask

**File**: `api.py`

```python
from flask import Flask, request, jsonify
from src.utils import load_hybrid_model, predict_malignancy
from src.preprocess import preprocess_image
from io import BytesIO
from PIL import Image
import numpy as np

app = Flask(__name__)
model = load_hybrid_model()

@app.route('/predict', methods=['POST'])
def predict():
    """REST endpoint for predictions."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    image_pil = Image.open(BytesIO(file.read()))
    image_array = np.array(image_pil)
    
    # Preprocess
    image_processed = preprocess_image_array(image_array)
    
    # Predict
    result = predict_malignancy(model, image_processed)
    
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=False, port=5000)
```

**Usage**:
```bash
curl -X POST -F "image=@test.png" http://localhost:5000/predict
```

### Database Logging

```python
from sqlalchemy import create_engine, Column, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()

class Prediction(Base):
    __tablename__ = 'predictions'
    
    id = Column(String, primary_key=True)
    image_path = Column(String)
    malignant_prob = Column(Float)
    prediction_class = Column(String)
    confidence = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)

# Create database
engine = create_engine('sqlite:///predictions.db')
Base.metadata.create_all(engine)
```

---

## 📈 Performance Optimization

### Model Quantization

```python
import tensorflow as tf

# Quantize model for faster inference
converter = tf.lite.TFLiteConverter.from_saved_model("saved_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("hybrid_model.tflite", "wb") as f:
    f.write(tflite_model)
```

### Inference Optimization

```python
# Batch predictions
def batch_predict(model, image_batch, batch_size=32):
    """Efficient batch prediction."""
    predictions = []
    for i in range(0, len(image_batch), batch_size):
        batch = image_batch[i:i+batch_size]
        batch_pred = model.predict(batch, verbose=0)
        predictions.extend(batch_pred)
    return np.array(predictions)
```

---

## 🚀 Deployment Optimization

### Docker with GPU

**File**: `Dockerfile`

```dockerfile
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y python3.10 python3-pip

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

**Build and Run**:
```bash
docker build -t cancer-detector .
docker run --gpus all -p 8501:8501 cancer-detector
```

---

## 📊 Model Monitoring

### Performance Tracking

```python
import json
from datetime import datetime

def log_prediction(prediction_result):
    """Log prediction for monitoring."""
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'probability': float(prediction_result['probability']),
        'prediction': prediction_result['class'],
        'confidence': float(prediction_result['confidence'])
    }
    
    with open('prediction_logs.jsonl', 'a') as f:
        f.write(json.dumps(log_entry) + '\n')

def analyze_predictions():
    """Analyze logged predictions."""
    predictions = []
    with open('prediction_logs.jsonl', 'r') as f:
        for line in f:
            predictions.append(json.loads(line))
    
    df = pd.DataFrame(predictions)
    print(df.describe())
```

---

## 🤝 Contributing Guidelines

1. **Fork the repository**
2. **Create feature branch**: `git checkout -b feature/new-feature`
3. **Make changes** with proper documentation
4. **Write tests** for new functionality
5. **Update README** and API_REFERENCE
6. **Submit pull request**

### Code Style
- Follow PEP 8
- Use type hints where possible
- Add docstrings to all functions
- Maximum 88 characters per line

### Commit Messages
```
[FEATURE] Add new model branch
[BUGFIX] Fix data preprocessing issue
[DOCS] Update API reference
[TEST] Add unit tests for module X
```

---

## 🎯 Future Enhancement Ideas

- [ ] Multi-magnification support (100X, 200X, 400X)
- [ ] Ensemble of multiple models
- [ ] Real-time inference optimization
- [ ] Mobile app (TensorFlow Lite)
- [ ] Federated learning support
- [ ] Advanced SHAP/LIME explanations
- [ ] Uncertainty quantification
- [ ] Attention visualization
- [ ] Data versioning and tracking
- [ ] Model fairness analysis

---

**Last Updated**: 2024
**Version**: 1.0
