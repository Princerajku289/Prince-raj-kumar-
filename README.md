# AI-Powered Medical Image Disease Detection

An advanced deep learning system for automated disease detection from medical images using Convolutional Neural Networks (CNN). This system can analyze X-rays, MRI scans, CT scans, and other medical imaging modalities to assist in early diagnosis of diseases like cancer, pneumonia, diabetic retinopathy, and more.

## Features

- **Multiple CNN Architectures**: Custom CNN, VGG16, ResNet50, and EfficientNet support
- **Transfer Learning**: Pre-trained ImageNet weights for improved performance
- **Data Augmentation**: Advanced preprocessing and augmentation pipeline
- **Model Checkpointing**: Automatic saving of best models during training
- **Early Stopping**: Prevents overfitting with intelligent training termination
- **Grad-CAM Visualization**: Heatmaps showing important regions for diagnosis
- **REST API**: Flask-based API for easy integration
- **Web Interface**: User-friendly web UI for image upload and prediction
- **Batch Prediction**: Process multiple images simultaneously
- **Comprehensive Metrics**: Accuracy, Precision, Recall, AUC tracking

## Technology Stack

- **Deep Learning**: TensorFlow 2.15, Keras
- **Computer Vision**: OpenCV, PIL
- **Data Processing**: NumPy, Scikit-learn
- **Visualization**: Matplotlib
- **API**: Flask, Flask-CORS
- **Image Processing**: Advanced preprocessing with CLAHE enhancement

## Project Structure

```
medical_image_detection/
├── models/
│   ├── __init__.py
│   └── cnn_model.py          # CNN architectures
├── utils/
│   ├── __init__.py
│   └── data_preprocessing.py # Data preprocessing utilities
├── api/
│   ├── __init__.py
│   └── app.py                # Flask API server
├── data/
│   ├── train/                # Training data directory
│   ├── test/                 # Testing data directory
│   └── sample_images/        # Sample images for testing
├── train.py                  # Training script
├── predict.py                # Inference script
└── __init__.py

saved_models/                 # Trained models
logs/                        # Training logs and TensorBoard data
requirements.txt             # Python dependencies
```

## Installation

### Prerequisites

- Python 3.9+
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Dependencies

```
tensorflow==2.15.0
keras==2.15.0
numpy==1.24.3
opencv-python==4.8.1.78
pillow==10.1.0
scikit-learn==1.3.2
matplotlib==3.8.2
flask==3.0.0
flask-cors==4.0.0
```

## Quick Start

### 1. Prepare Your Data

Organize your medical images in the following directory structure:

```
medical_image_detection/data/train/
├── normal/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── disease/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

For multi-class classification:

```
medical_image_detection/data/train/
├── class1/
├── class2/
├── class3/
└── ...
```

### 2. Train a Model

```bash
cd medical_image_detection
python train.py
```

The training script will:
- Load and preprocess your data
- Apply data augmentation
- Train the model with early stopping
- Save the best model checkpoint
- Generate training history plots
- Log metrics to TensorBoard

### 3. Make Predictions

#### Command Line

```bash
python predict.py \
  --model saved_models/model_custom_20241116.h5 \
  --config saved_models/config.json \
  --image path/to/medical_image.jpg \
  --visualize \
  --output prediction_result.png
```

#### Generate Attention Heatmap

```bash
python predict.py \
  --model saved_models/model_custom_20241116.h5 \
  --image path/to/medical_image.jpg \
  --heatmap \
  --output heatmap_result.png
```

### 4. Run the Web API

```bash
cd medical_image_detection/api
python app.py \
  --model ../saved_models/model_custom_20241116.h5 \
  --config ../saved_models/config.json \
  --host 0.0.0.0 \
  --port 5000
```

Access the web interface at `http://localhost:5000`

## API Documentation

### Endpoints

#### 1. Health Check

```http
GET /health
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

#### 2. Predict Single Image

```http
POST /predict
Content-Type: multipart/form-data

file: <image_file>
```

Response:
```json
{
  "predicted_class": "Disease",
  "confidence": 0.95,
  "class_index": 1,
  "probabilities": {
    "Normal": 0.05,
    "Disease": 0.95
  }
}
```

#### 3. Batch Prediction

```http
POST /predict_batch
Content-Type: multipart/form-data

files[]: <image_file_1>
files[]: <image_file_2>
```

Response:
```json
{
  "results": [
    {
      "filename": "image1.jpg",
      "predicted_class": "Disease",
      "confidence": 0.95
    }
  ],
  "total": 2
}
```

#### 4. Model Information

```http
GET /model_info
```

Response:
```json
{
  "class_names": ["Normal", "Disease"],
  "input_shape": [224, 224, 3],
  "architecture": "custom",
  "num_classes": 2
}
```

## Configuration

### Model Configuration

Edit the configuration in `train.py`:

```python
config = {
    'input_shape': (224, 224, 3),     # Input image dimensions
    'num_classes': 2,                  # Number of disease classes
    'architecture': 'custom',          # 'custom', 'vgg16', 'resnet50', 'efficientnet'
    'weights': 'imagenet',             # Pre-trained weights
    'learning_rate': 0.001,            # Initial learning rate
    'batch_size': 32,                  # Training batch size
    'epochs': 50,                      # Maximum training epochs
    'augment': True,                   # Enable data augmentation
    'validation_split': 0.2,           # Validation split ratio
    'early_stopping_patience': 15,     # Early stopping patience
    'reduce_lr_patience': 5,           # LR reduction patience
}
```

## Model Architectures

### 1. Custom CNN

A custom-built CNN optimized for medical images:
- 4 Convolutional blocks with BatchNormalization
- Progressive feature extraction (32 → 64 → 128 → 256 filters)
- Dropout regularization to prevent overfitting
- Dense layers for classification

### 2. Transfer Learning Models

Pre-trained models fine-tuned for medical images:
- **VGG16**: Deep architecture with small filters
- **ResNet50**: Residual connections for deeper networks
- **EfficientNet**: Compound scaling for efficiency

## Data Preprocessing

### Features

1. **Image Loading**: Multi-format support (JPG, PNG, TIFF, DICOM)
2. **Resizing**: Automatic resizing to target dimensions
3. **Normalization**: Pixel value normalization to [0, 1]
4. **CLAHE Enhancement**: Contrast enhancement for medical images
5. **Augmentation**:
   - Random rotation (±20°)
   - Width/height shifts (10%)
   - Zoom (10%)
   - Horizontal/vertical flips
   - Brightness adjustment
   - Channel shifts

## Training Features

### Callbacks

1. **ModelCheckpoint**: Saves best model based on validation loss
2. **EarlyStopping**: Stops training when validation loss plateaus
3. **ReduceLROnPlateau**: Reduces learning rate when improvement stalls
4. **TensorBoard**: Real-time training visualization
5. **CSVLogger**: Logs metrics to CSV for analysis

### Monitoring

View training progress with TensorBoard:

```bash
tensorboard --logdir logs/
```

## Evaluation Metrics

The system tracks multiple metrics:

- **Accuracy**: Overall prediction accuracy
- **Precision**: Positive predictive value
- **Recall**: Sensitivity/True positive rate
- **AUC**: Area under ROC curve
- **Loss**: Model loss function value

## Grad-CAM Visualization

Generate attention heatmaps to understand which regions the model focuses on:

```python
from predict import DiseasePredictor

predictor = DiseasePredictor('saved_models/model.h5')
heatmap = predictor.generate_heatmap('image.jpg', save_path='heatmap.png')
```

## Use Cases

1. **Chest X-Ray Analysis**: Pneumonia, tuberculosis, COVID-19 detection
2. **Retinal Imaging**: Diabetic retinopathy screening
3. **Brain MRI**: Tumor detection and classification
4. **Skin Lesions**: Melanoma and skin cancer detection
5. **CT Scans**: Lung nodule detection

## Performance Optimization

### Tips for Better Results

1. **Data Quality**: Use high-resolution, properly labeled images
2. **Balanced Dataset**: Ensure equal representation of classes
3. **Data Augmentation**: Enable for small datasets
4. **Transfer Learning**: Use pre-trained models for limited data
5. **Fine-tuning**: Unfreeze and retrain base model layers
6. **Hyperparameter Tuning**: Experiment with learning rate, batch size
7. **Ensemble Methods**: Combine multiple models for better accuracy

## Limitations and Disclaimers

This system is designed for research and educational purposes. Important considerations:

1. **Not a Replacement**: This tool assists but does not replace professional medical diagnosis
2. **Requires Validation**: Clinical validation required before medical use
3. **Regulatory Compliance**: Must comply with medical device regulations
4. **Data Privacy**: Ensure HIPAA/GDPR compliance when handling patient data
5. **Bias**: Model performance depends on training data diversity

## Contributing

Contributions are welcome! Areas for improvement:

- Additional model architectures
- Support for 3D medical imaging
- Multi-modal fusion (combining different imaging types)
- Uncertainty quantification
- Explainability improvements
- Performance optimizations

## License

This project is for educational and research purposes.

## Citation

If you use this project in your research, please cite:

```
AI-Powered Medical Image Disease Detection System
Using Convolutional Neural Networks
2024
```

## References

- TensorFlow Documentation: https://www.tensorflow.org/
- Keras Applications: https://keras.io/api/applications/
- Medical Image Analysis papers
- CNN architectures for medical imaging

## Support

For questions and support:
- Open an issue on GitHub
- Check documentation
- Review example notebooks

## Acknowledgments

- TensorFlow and Keras teams
- Medical imaging research community
- Open-source contributors

---

**Built with TensorFlow, Keras, and Flask**