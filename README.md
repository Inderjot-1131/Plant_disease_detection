# Plant Disease Prediction

A deep learning project to predict and classify plant diseases using convolutional neural networks (CNN). The model can identify 38 different plant diseases across multiple crop types including apples, tomatoes, grapes, corn, potatoes, and more.

## Project Overview

This project implements a CNN-based image classification system to automatically detect and classify plant diseases from leaf images. The model is trained on a large dataset containing 70,295 training images, 17,572 validation images, and 33 test images across 38 disease classes.

### Dataset Structure

```
dataset/
├── train/           # 70,295 training images (38 classes)
├── valid/           # 17,572 validation images (38 classes)
└── test/            # 33 test images for evaluation
```

### Supported Plant Disease Classes (38 Total)

The model can identify the following plant diseases:

**Apple (4 classes)**
- Apple___Apple_scab
- Apple___Black_rot
- Apple___Cedar_apple_rust
- Apple___healthy

**Blueberry (1 class)**
- Blueberry___healthy

**Cherry (2 classes)**
- Cherry_(including_sour)___Powdery_mildew
- Cherry_(including_sour)___healthy

**Corn/Maize (4 classes)**
- Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot
- Corn_(maize)___Common_rust_
- Corn_(maize)___Northern_Leaf_Blight
- Corn_(maize)___healthy

**Grape (4 classes)**
- Grape___Black_rot
- Grape___Esca_(Black_Measles)
- Grape___Leaf_blight_(Isariopsis_Leaf_Spot)
- Grape___healthy

**Orange (1 class)**
- Orange___Haunglongbing_(Citrus_greening)

**Peach (2 classes)**
- Peach___Bacterial_spot
- Peach___healthy

**Pepper/Bell (2 classes)**
- Pepper,_bell___Bacterial_spot
- Pepper,_bell___healthy

**Potato (3 classes)**
- Potato___Early_blight
- Potato___Late_blight
- Potato___healthy

**Raspberry (1 class)**
- Raspberry___healthy

**Soybean (1 class)**
- Soybean___healthy

**Squash (1 class)**
- Squash___Powdery_mildew

**Strawberry (2 classes)**
- Strawberry___Leaf_scorch
- Strawberry___healthy

**Tomato (11 classes)**
- Tomato___Bacterial_spot
- Tomato___Early_blight
- Tomato___Late_blight
- Tomato___Leaf_Mold
- Tomato___Septoria_leaf_spot
- Tomato___Spider_mites Two-spotted_spider_mite
- Tomato___Target_Spot
- Tomato___Tomato_Yellow_Leaf_Curl_Virus
- Tomato___Tomato_mosaic_virus
- Tomato___healthy

## Requirements

- Python 3.7+
- TensorFlow 2.x
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- OpenCV (cv2)
- PIL/Pillow

### Install Dependencies

```bash
pip install tensorflow keras numpy pandas matplotlib seaborn scikit-learn opencv-python pillow
```

## Project Files

### Notebooks

1. **Train_plant_disease.ipynb**
   - Data loading and preprocessing
   - Model architecture and training
   - Evaluation on training/validation/test sets
   - Model saving and metrics visualization
   - Confusion matrix generation
   - **Model Architecture**: 5 Convolutional blocks with MaxPooling, Dropout layers, and Dense layers
   - **Output Classes**: 38 plant disease classes
   - **Image Size**: 128×128 pixels
   - **Batch Size**: 32

2. **Test_Plant_Disease.ipynb**
   - Load trained model
   - Single image prediction
   - Display prediction results with confidence scores
   - Class mapping visualization

### Data Files

- `trained_model.keras` - Trained model in Keras format (recommended)
- `trained_model.h5` - Trained model in H5 format (legacy)
- `class_names.json` - List of 38 plant disease class names
- `training_hist.json` - Training history metrics

### Supporting Files

- `splitter.py` - Dataset splitting utility for data preprocessing

## Model Architecture

The CNN model consists of:

- **Input Layer**: 128×128 RGB images
- **Convolutional Blocks** (5 total):
  - Block 1: Conv2D(32) + Conv2D(32) + MaxPool2D
  - Block 2: Conv2D(64) + Conv2D(64) + MaxPool2D
  - Block 3: Conv2D(128) + Conv2D(128) + MaxPool2D
  - Block 4: Conv2D(256) + Conv2D(256) + MaxPool2D
  - Block 5: Conv2D(512) + Conv2D(512) + MaxPool2D
- **Regularization**: Dropout(0.35) after pooling, Dropout(0.5) before dense layers
- **Dense Layers**:
  - Dense(300, activation='relu')
  - Dropout(0.5)
  - Dense(38, activation='softmax') - Output layer for 38 classes
- **Optimizer**: Adam (learning_rate=0.0001)
- **Loss Function**: Categorical Crossentropy
- **Metrics**: Accuracy

## How to Use

### 1. Training the Model

```python
# Run the training notebook
jupyter notebook Train_plant_disease.ipynb
```

The notebook will:
- Load and preprocess training/validation images
- Build and compile the CNN model
- Train for 25 epochs
- Evaluate on validation and test sets
- Save the trained model and class names
- Generate confusion matrix visualization

### 2. Making Predictions

```python
# Run the test notebook
jupyter notebook Test_Plant_Disease.ipynb
```

Steps:
1. Load the trained model
2. Load a test image
3. Preprocess (resize to 128×128)
4. Get predictions with confidence scores
5. Display results

### 3. Using the Model Programmatically

```python
import tensorflow as tf
import json
import numpy as np
from PIL import Image

# Load model and class names
model = tf.keras.models.load_model('trained_model.keras')

with open('class_names.json', 'r') as f:
    class_names = json.load(f)

# Load and preprocess image
image = Image.open('test_image.jpg').resize((128, 128))
image_array = np.array(image, dtype=np.float32)
image_array = np.expand_dims(image_array, axis=0)

# Make prediction
predictions = model.predict(image_array)
predicted_class_idx = np.argmax(predictions[0])
confidence = float(predictions[0][predicted_class_idx]) * 100

print(f"Predicted: {class_names[predicted_class_idx]}")
print(f"Confidence: {confidence:.2f}%")

# Get top 5 predictions
top_5_indices = np.argsort(predictions[0])[::-1][:5]
for i, idx in enumerate(top_5_indices, 1):
    print(f"{i}. {class_names[idx]}: {predictions[0][idx]*100:.2f}%")
```

## Training Results

- **Training Accuracy**: Varies based on number of epochs (see `training_hist.json`)
- **Validation Set**: 17,572 images across 38 classes
- **Test Set**: 33 images for final evaluation
- **Model Size**: ~200 MB (Keras format)

## Dataset Information

### Image Characteristics

- **Format**: JPG/JPEG images
- **Resolution**: Variable (resized to 128×128 for training)
- **Color Mode**: RGB
- **Total Images**: 87,900 (70,295 train + 17,572 valid + 33 test)

### Class Distribution

The dataset includes:
- **Healthy Plants**: 12 classes
- **Diseased Plants**: 26 classes
- **Disease Types**: Fungal, bacterial, viral, and pest-related

## Performance Metrics

The trained model provides:

1. **Accuracy**: Overall classification accuracy
2. **Precision**: For each disease class
3. **Recall**: Sensitivity for each disease class
4. **F1-Score**: Harmonic mean of precision and recall
5. **Confusion Matrix**: Shows misclassifications

See `training_hist.json` for detailed training metrics.

## Preprocessing Details

Training/Validation Images:
- Resized to 128×128 pixels
- RGB color mode
- Batch size: 32
- Shuffle: True (training), True (validation)
- Label mode: Categorical

Test Images:
- Resized to 128×128 pixels
- RGB color mode
- Batch size: 32
- Shuffle: False
- No labels (flat directory structure)

## Model Evaluation

The model is evaluated using:

1. **Training Set**: Metrics after each epoch
2. **Validation Set**: Loss and accuracy during training
3. **Test Set**: Final evaluation metrics
4. **Confusion Matrix**: Shows per-class performance
5. **Classification Report**: Precision, recall, F1-score per class

## Troubleshooting

### Issue: Model not found
**Solution**: Ensure `trained_model.keras` or `trained_model.h5` exists in the project directory

### Issue: File not found errors
**Solution**: Run notebooks from the project root directory
```bash
cd /Users/inderjot1131/Desktop/Plant_Disease_Prediction
```

### Issue: Out of memory errors
**Solution**: Reduce batch size in the notebooks:
```python
# Change batch_size parameter
batch_size=16  # Instead of 32
```

### Issue: Poor predictions
**Solution**: 
- Ensure images are clear and well-lit
- Images should be at least 128×128 pixels
- Ensure proper color mode (RGB)

## Future Improvements

1. **Data Augmentation**: Implement rotation, flip, brightness adjustments
2. **Transfer Learning**: Use pre-trained models (ResNet, MobileNet, EfficientNet)
3. **Ensemble Methods**: Combine multiple models for better accuracy
4. **Real-time Detection**: Deploy on mobile or web applications
5. **Grad-CAM Visualization**: Show which parts of the image influenced predictions
6. **Disease Severity Levels**: Classify by disease severity (mild, moderate, severe)
7. **Multi-label Classification**: Detect multiple diseases in one image

## Common Commands

```bash
# Navigate to project
cd /Users/inderjot1131/Desktop/Plant_Disease_Prediction

# Start Jupyter
jupyter notebook

# List all classes
python -c "import json; classes = json.load(open('class_names.json')); print('\n'.join(classes))"

# Count images per class
ls -1d dataset/train/*/ | while read dir; do echo "$(basename "$dir"): $(ls "$dir" | wc -l)"; done
```

## License

This project is provided as-is for research and educational purposes.

## Contact & Support

For questions or issues, please refer to the notebook comments and the code documentation.

---

**Last Updated**: March 2026
**Dataset**: PlantVillage Dataset (Modified)
**Framework**: TensorFlow/Keras
**Model Type**: Convolutional Neural Network (CNN)
