"""
Training Script for Medical Image Disease Detection
Supports custom training with callbacks, model checkpointing, and evaluation
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)

from models.cnn_model import create_model
from utils.data_preprocessing import MedicalImagePreprocessor


class MedicalImageTrainer:
    """
    Trainer class for medical image classification models
    """

    def __init__(self, config):
        """
        Initialize trainer with configuration

        Args:
            config: Dictionary containing training configuration
        """
        self.config = config
        self.model = None
        self.model_builder = None
        self.history = None
        self.class_names = None

        # Create output directories
        self.model_dir = config.get('model_dir', 'saved_models')
        self.log_dir = config.get('log_dir', 'logs')
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    def prepare_data(self, data_dir):
        """
        Prepare data for training

        Args:
            data_dir: Directory containing training data

        Returns:
            train_generator, validation_generator, class_names
        """
        preprocessor = MedicalImagePreprocessor(
            target_size=self.config.get('input_shape', (224, 224))[:2],
            normalize=True,
            augment=self.config.get('augment', True)
        )

        train_gen, val_gen, class_names = preprocessor.load_dataset_from_directory(
            data_dir=data_dir,
            batch_size=self.config.get('batch_size', 32),
            validation_split=self.config.get('validation_split', 0.2),
            seed=self.config.get('seed', 42)
        )

        self.class_names = class_names
        print(f"Classes: {class_names}")
        print(f"Training samples: {train_gen.n}")
        print(f"Validation samples: {val_gen.n}")

        return train_gen, val_gen, class_names

    def build_model(self):
        """
        Build and compile the model
        """
        self.model, self.model_builder = create_model(self.config)
        print("\nModel Architecture:")
        self.model.summary()
        return self.model

    def get_callbacks(self, checkpoint_path=None):
        """
        Create training callbacks

        Args:
            checkpoint_path: Path to save model checkpoints

        Returns:
            List of callbacks
        """
        if checkpoint_path is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            checkpoint_path = os.path.join(
                self.model_dir,
                f"model_{self.config.get('architecture', 'custom')}_{timestamp}.h5"
            )

        callbacks = [
            # Save best model
            ModelCheckpoint(
                filepath=checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1,
                mode='min'
            ),

            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=self.config.get('early_stopping_patience', 15),
                verbose=1,
                restore_best_weights=True,
                mode='min'
            ),

            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.config.get('reduce_lr_patience', 5),
                verbose=1,
                min_lr=1e-7,
                mode='min'
            ),

            # TensorBoard logging
            TensorBoard(
                log_dir=os.path.join(self.log_dir, datetime.now().strftime("%Y%m%d-%H%M%S")),
                histogram_freq=1,
                write_graph=True
            ),

            # CSV Logger
            CSVLogger(
                os.path.join(self.log_dir, 'training_log.csv'),
                append=True
            )
        ]

        return callbacks

    def train(self, train_generator, validation_generator, epochs=None):
        """
        Train the model

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs

        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()

        if epochs is None:
            epochs = self.config.get('epochs', 50)

        callbacks = self.get_callbacks()

        print(f"\nStarting training for {epochs} epochs...")
        print(f"Architecture: {self.config.get('architecture', 'custom')}")
        print(f"Batch size: {self.config.get('batch_size', 32)}")
        print(f"Learning rate: {self.config.get('learning_rate', 0.001)}")

        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator,
            callbacks=callbacks,
            verbose=1
        )

        print("\nTraining completed!")
        return self.history

    def evaluate(self, test_generator):
        """
        Evaluate the model on test data

        Args:
            test_generator: Test data generator

        Returns:
            Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        print("\nEvaluating model...")
        results = self.model.evaluate(test_generator, verbose=1)

        metrics = {}
        for i, metric_name in enumerate(self.model.metrics_names):
            metrics[metric_name] = results[i]
            print(f"{metric_name}: {results[i]:.4f}")

        return metrics

    def plot_training_history(self, save_path=None):
        """
        Plot training history

        Args:
            save_path: Path to save the plot
        """
        if self.history is None:
            raise ValueError("No training history available")

        history_dict = self.history.history

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)

        # Plot loss
        axes[0, 0].plot(history_dict['loss'], label='Training Loss')
        axes[0, 0].plot(history_dict['val_loss'], label='Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss over Epochs')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Plot accuracy
        axes[0, 1].plot(history_dict['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(history_dict['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy over Epochs')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Plot precision
        if 'precision' in history_dict:
            axes[1, 0].plot(history_dict['precision'], label='Training Precision')
            axes[1, 0].plot(history_dict['val_precision'], label='Validation Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].set_title('Precision over Epochs')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # Plot recall
        if 'recall' in history_dict:
            axes[1, 1].plot(history_dict['recall'], label='Training Recall')
            axes[1, 1].plot(history_dict['val_recall'], label='Validation Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].set_title('Recall over Epochs')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        else:
            plt.savefig(os.path.join(self.log_dir, 'training_history.png'), dpi=300)

        plt.close()

    def save_config(self, filepath=None):
        """
        Save training configuration

        Args:
            filepath: Path to save configuration
        """
        if filepath is None:
            filepath = os.path.join(self.model_dir, 'config.json')

        config_to_save = self.config.copy()
        if self.class_names:
            config_to_save['class_names'] = self.class_names

        with open(filepath, 'w') as f:
            json.dump(config_to_save, f, indent=4)

        print(f"Configuration saved to {filepath}")


def main():
    """
    Main training function with example configuration
    """
    # Example configuration
    config = {
        'input_shape': (224, 224, 3),
        'num_classes': 2,  # Binary classification: Normal vs Disease
        'architecture': 'custom',  # Options: 'custom', 'vgg16', 'resnet50', 'efficientnet'
        'weights': 'imagenet',  # For transfer learning
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 50,
        'augment': True,
        'validation_split': 0.2,
        'early_stopping_patience': 15,
        'reduce_lr_patience': 5,
        'seed': 42,
        'model_dir': 'saved_models',
        'log_dir': 'logs'
    }

    print("=" * 80)
    print("Medical Image Disease Detection - Training")
    print("=" * 80)

    # Initialize trainer
    trainer = MedicalImageTrainer(config)

    # Note: You need to provide your data directory
    # The directory should have structure:
    # data/
    #   class1/
    #     img1.jpg
    #     img2.jpg
    #   class2/
    #     img1.jpg
    #     img2.jpg

    data_dir = 'medical_image_detection/data/train'

    if os.path.exists(data_dir):
        # Prepare data
        train_gen, val_gen, class_names = trainer.prepare_data(data_dir)

        # Build model
        trainer.build_model()

        # Train model
        history = trainer.train(train_gen, val_gen)

        # Plot training history
        trainer.plot_training_history()

        # Save configuration
        trainer.save_config()

        print("\nTraining pipeline completed successfully!")
    else:
        print(f"\nData directory '{data_dir}' not found.")
        print("Please organize your data in the following structure:")
        print("medical_image_detection/data/train/")
        print("  class1/")
        print("    img1.jpg")
        print("    img2.jpg")
        print("  class2/")
        print("    img1.jpg")
        print("    img2.jpg")
        print("\nModel architecture has been created and saved.")


if __name__ == '__main__':
    main()
