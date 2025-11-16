# Quick Start Guide

Get started with the AI-Powered Medical Image Disease Detection system in 5 minutes!

## Prerequisites

- Python 3.9+
- pip installed
- At least 4GB RAM
- Medical image dataset (optional for testing)

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install TensorFlow, Keras, OpenCV, Flask, and other required packages.

## Step 2: Prepare Your Data (Optional)

If you have medical images, organize them like this:

```
medical_image_detection/data/train/
├── normal/
│   ├── image1.jpg
│   ├── image2.jpg
└── disease/
    ├── image1.jpg
    ├── image2.jpg
```

If you don't have data, you can still explore the code and architecture.

## Step 3: Explore the Examples

Run the example usage script:

```bash
cd medical_image_detection
python example_usage.py
```

Choose an option:
- Option 9: Model Comparison (no data needed)
- Option 8: Data Augmentation Demo (no data needed)

## Step 4: Train a Model (If you have data)

```bash
cd medical_image_detection
python train.py
```

The script will:
- Load your data
- Train the model
- Save the best model
- Generate training plots

## Step 5: Make Predictions (After training)

```bash
python predict.py \
  --model saved_models/your_model.h5 \
  --image path/to/test_image.jpg \
  --visualize
```

## Step 6: Start the Web API (After training)

```bash
cd medical_image_detection/api
python app.py \
  --model ../saved_models/your_model.h5 \
  --config ../saved_models/config.json
```

Open your browser to `http://localhost:5000`

## Quick Architecture Overview

### Custom CNN Model

```python
from medical_image_detection.models.cnn_model import MedicalImageCNN

model_builder = MedicalImageCNN(
    input_shape=(224, 224, 3),
    num_classes=2,
    architecture='custom'
)

model = model_builder.build_model()
model = model_builder.compile_model()
```

### Transfer Learning

```python
model_builder = MedicalImageCNN(
    input_shape=(224, 224, 3),
    num_classes=2,
    architecture='resnet50',
    weights='imagenet'
)

model = model_builder.build_model()
```

### Data Preprocessing

```python
from medical_image_detection.utils.data_preprocessing import MedicalImagePreprocessor

preprocessor = MedicalImagePreprocessor(
    target_size=(224, 224),
    normalize=True,
    augment=True
)

image = preprocessor.preprocess_image('path/to/image.jpg')
```

### Make Predictions

```python
from medical_image_detection.predict import DiseasePredictor

predictor = DiseasePredictor('saved_models/model.h5')
result = predictor.predict_single_image('image.jpg')

print(f"Prediction: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Common Use Cases

### 1. Binary Classification (Normal vs Disease)

```python
config = {
    'input_shape': (224, 224, 3),
    'num_classes': 2,
    'architecture': 'custom',
}
```

### 2. Multi-class Classification

```python
config = {
    'input_shape': (224, 224, 3),
    'num_classes': 5,  # 5 disease types
    'architecture': 'resnet50',
    'weights': 'imagenet'
}
```

### 3. Fine-tuning Pre-trained Model

```python
from medical_image_detection.train import MedicalImageTrainer

config = {
    'architecture': 'resnet50',
    'weights': 'imagenet',
    'learning_rate': 0.0001,  # Lower LR for fine-tuning
}

trainer = MedicalImageTrainer(config)
# ... train model ...

# Unfreeze base model for fine-tuning
trainer.model_builder.unfreeze_base_model(num_layers=20)
trainer.model.compile(optimizer='adam', loss='binary_crossentropy')
# Continue training
```

## Tips for Success

1. **Start Small**: Begin with a small dataset to verify everything works
2. **Use Transfer Learning**: For limited data, use pre-trained models
3. **Monitor Training**: Use TensorBoard to visualize training progress
4. **Augment Data**: Enable augmentation for small datasets
5. **Adjust Hyperparameters**: Experiment with learning rate and batch size

## Troubleshooting

### Out of Memory Error

Reduce batch size:
```python
config['batch_size'] = 16  # or even 8
```

### Model Not Learning

Try lower learning rate:
```python
config['learning_rate'] = 0.0001
```

### Overfitting

- Enable data augmentation
- Add more dropout
- Use regularization
- Get more training data

### Underfitting

- Increase model complexity
- Train for more epochs
- Reduce dropout
- Check data quality

## Next Steps

1. Read the full README.md for detailed documentation
2. Explore the code in `models/` and `utils/`
3. Customize the model architecture for your use case
4. Add your own preprocessing steps
5. Deploy the API to production

## Resources

- TensorFlow: https://www.tensorflow.org/
- Keras Applications: https://keras.io/api/applications/
- Medical Image Datasets:
  - NIH Chest X-ray: https://www.kaggle.com/nih-chest-xrays
  - RSNA Pneumonia: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge
  - Diabetic Retinopathy: https://www.kaggle.com/c/diabetic-retinopathy-detection

## Need Help?

- Check example_usage.py for working code examples
- Review the code comments and docstrings
- Test with the included example configurations

Happy coding!
