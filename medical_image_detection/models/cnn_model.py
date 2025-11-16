"""
Convolutional Neural Network Model for Medical Image Classification
Supports various medical imaging modalities (X-ray, MRI, CT scans)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50, EfficientNetB0
import numpy as np


class MedicalImageCNN:
    """
    CNN Model for Medical Image Disease Detection
    Supports multiple architectures: custom CNN, VGG16, ResNet50, EfficientNet
    """

    def __init__(self, input_shape=(224, 224, 3), num_classes=2,
                 architecture='custom', weights='imagenet'):
        """
        Initialize the CNN model

        Args:
            input_shape: Input image dimensions (height, width, channels)
            num_classes: Number of disease classes to predict
            architecture: Model architecture ('custom', 'vgg16', 'resnet50', 'efficientnet')
            weights: Pre-trained weights ('imagenet' or None)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.architecture = architecture
        self.weights = weights if architecture != 'custom' else None
        self.model = None

    def build_custom_cnn(self):
        """
        Build a custom CNN architecture optimized for medical images
        """
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu',
                         input_shape=self.input_shape, padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            # Output Layer
            layers.Dense(self.num_classes, activation='softmax' if self.num_classes > 2 else 'sigmoid')
        ])

        return model

    def build_transfer_learning_model(self):
        """
        Build a transfer learning model using pre-trained architectures
        """
        # Load base model without top layers
        if self.architecture == 'vgg16':
            base_model = VGG16(weights=self.weights, include_top=False,
                              input_shape=self.input_shape)
        elif self.architecture == 'resnet50':
            base_model = ResNet50(weights=self.weights, include_top=False,
                                 input_shape=self.input_shape)
        elif self.architecture == 'efficientnet':
            base_model = EfficientNetB0(weights=self.weights, include_top=False,
                                       input_shape=self.input_shape)
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")

        # Freeze base model layers for transfer learning
        base_model.trainable = False

        # Add custom classification head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax' if self.num_classes > 2 else 'sigmoid')
        ])

        return model

    def build_model(self):
        """
        Build the complete model based on selected architecture
        """
        if self.architecture == 'custom':
            self.model = self.build_custom_cnn()
        else:
            self.model = self.build_transfer_learning_model()

        return self.model

    def compile_model(self, learning_rate=0.001, metrics=None):
        """
        Compile the model with optimizer, loss, and metrics

        Args:
            learning_rate: Learning rate for optimizer
            metrics: List of metrics to track
        """
        if self.model is None:
            self.build_model()

        if metrics is None:
            metrics = ['accuracy',
                      keras.metrics.Precision(name='precision'),
                      keras.metrics.Recall(name='recall'),
                      keras.metrics.AUC(name='auc')]

        loss = 'binary_crossentropy' if self.num_classes == 2 else 'categorical_crossentropy'

        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )

        return self.model

    def get_model_summary(self):
        """
        Get model architecture summary
        """
        if self.model is None:
            self.build_model()
        return self.model.summary()

    def unfreeze_base_model(self, num_layers=None):
        """
        Unfreeze base model layers for fine-tuning

        Args:
            num_layers: Number of layers to unfreeze from the end (None = all layers)
        """
        if self.architecture == 'custom':
            print("Custom model doesn't have frozen layers")
            return

        base_model = self.model.layers[0]
        base_model.trainable = True

        if num_layers is not None:
            # Freeze all layers except the last num_layers
            for layer in base_model.layers[:-num_layers]:
                layer.trainable = False

        print(f"Base model unfrozen. Trainable layers: {sum([1 for layer in base_model.layers if layer.trainable])}")

    def save_model(self, filepath):
        """
        Save the trained model

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not built yet")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a pre-trained model

        Args:
            filepath: Path to the saved model
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model


def create_model(config):
    """
    Factory function to create and compile a model based on configuration

    Args:
        config: Dictionary containing model configuration

    Returns:
        Compiled Keras model
    """
    model_builder = MedicalImageCNN(
        input_shape=config.get('input_shape', (224, 224, 3)),
        num_classes=config.get('num_classes', 2),
        architecture=config.get('architecture', 'custom'),
        weights=config.get('weights', 'imagenet')
    )

    model = model_builder.compile_model(
        learning_rate=config.get('learning_rate', 0.001),
        metrics=config.get('metrics', None)
    )

    return model, model_builder
