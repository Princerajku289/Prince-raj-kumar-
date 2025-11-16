"""
Data Preprocessing and Augmentation utilities for Medical Images
Handles image loading, preprocessing, and augmentation
"""

import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
from sklearn.model_selection import train_test_split


class MedicalImagePreprocessor:
    """
    Preprocessor for medical images with augmentation capabilities
    """

    def __init__(self, target_size=(224, 224), normalize=True, augment=True):
        """
        Initialize the preprocessor

        Args:
            target_size: Target image size (height, width)
            normalize: Whether to normalize pixel values to [0, 1]
            augment: Whether to apply data augmentation
        """
        self.target_size = target_size
        self.normalize = normalize
        self.augment = augment

    def load_image(self, image_path):
        """
        Load an image from file path

        Args:
            image_path: Path to the image file

        Returns:
            Loaded image as numpy array
        """
        try:
            # Load image using PIL
            img = Image.open(image_path)

            # Convert grayscale to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # Resize image
            img = img.resize(self.target_size, Image.LANCZOS)

            # Convert to numpy array
            img_array = np.array(img)

            return img_array
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None

    def preprocess_image(self, image):
        """
        Preprocess a single image

        Args:
            image: Input image (numpy array or path)

        Returns:
            Preprocessed image
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = self.load_image(image)

        if image is None:
            return None

        # Normalize pixel values
        if self.normalize:
            image = image.astype(np.float32) / 255.0

        return image

    def apply_clahe(self, image):
        """
        Apply Contrast Limited Adaptive Histogram Equalization
        Useful for enhancing medical image contrast

        Args:
            image: Input image

        Returns:
            Enhanced image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)

        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Convert back to RGB
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        enhanced = enhanced.astype(np.float32) / 255.0

        return enhanced

    def create_augmentation_generator(self, rotation_range=20, width_shift_range=0.1,
                                     height_shift_range=0.1, zoom_range=0.1,
                                     horizontal_flip=True, vertical_flip=False,
                                     fill_mode='nearest'):
        """
        Create an image data augmentation generator

        Args:
            rotation_range: Degree range for random rotations
            width_shift_range: Fraction of total width for horizontal shifts
            height_shift_range: Fraction of total height for vertical shifts
            zoom_range: Range for random zoom
            horizontal_flip: Whether to randomly flip images horizontally
            vertical_flip: Whether to randomly flip images vertically
            fill_mode: Strategy for filling newly created pixels

        Returns:
            ImageDataGenerator object
        """
        if not self.augment:
            datagen = ImageDataGenerator(
                rescale=1./255 if self.normalize else None
            )
        else:
            datagen = ImageDataGenerator(
                rescale=1./255 if self.normalize else None,
                rotation_range=rotation_range,
                width_shift_range=width_shift_range,
                height_shift_range=height_shift_range,
                zoom_range=zoom_range,
                horizontal_flip=horizontal_flip,
                vertical_flip=vertical_flip,
                fill_mode=fill_mode,
                brightness_range=[0.8, 1.2],
                channel_shift_range=0.1
            )

        return datagen

    def load_dataset_from_directory(self, data_dir, batch_size=32,
                                   validation_split=0.2, seed=42):
        """
        Load dataset from directory structure

        Directory structure should be:
        data_dir/
            class1/
                img1.jpg
                img2.jpg
            class2/
                img1.jpg
                img2.jpg

        Args:
            data_dir: Root directory containing class subdirectories
            batch_size: Batch size for training
            validation_split: Fraction of data to use for validation
            seed: Random seed for reproducibility

        Returns:
            train_generator, validation_generator, class_names
        """
        # Create augmentation generator for training
        train_datagen = self.create_augmentation_generator()

        # Create generator for validation (no augmentation)
        val_datagen = ImageDataGenerator(
            rescale=1./255 if self.normalize else None
        )

        # Training data generator
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='binary' if len(os.listdir(data_dir)) == 2 else 'categorical',
            subset='training',
            validation_split=validation_split,
            seed=seed,
            shuffle=True
        )

        # Validation data generator
        validation_generator = val_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='binary' if len(os.listdir(data_dir)) == 2 else 'categorical',
            subset='validation',
            validation_split=validation_split,
            seed=seed,
            shuffle=False
        )

        class_names = list(train_generator.class_indices.keys())

        return train_generator, validation_generator, class_names

    def prepare_image_for_prediction(self, image_path):
        """
        Prepare a single image for model prediction

        Args:
            image_path: Path to the image

        Returns:
            Preprocessed image ready for prediction (with batch dimension)
        """
        image = self.preprocess_image(image_path)
        if image is None:
            return None

        # Add batch dimension
        image = np.expand_dims(image, axis=0)

        return image


class DatasetLoader:
    """
    Utility class for loading and preparing medical image datasets
    """

    @staticmethod
    def load_from_arrays(X, y, test_size=0.2, validation_size=0.1, random_state=42):
        """
        Load dataset from numpy arrays

        Args:
            X: Image data array
            y: Labels array
            test_size: Fraction of data to use for testing
            validation_size: Fraction of training data to use for validation
            random_state: Random seed

        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        # Split into train+val and test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Split train+val into train and validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_size_adjusted,
            random_state=random_state, stratify=y_train_val
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    @staticmethod
    def create_tf_dataset(X, y, batch_size=32, shuffle=True, augment=False):
        """
        Create TensorFlow dataset from arrays

        Args:
            X: Image data
            y: Labels
            batch_size: Batch size
            shuffle: Whether to shuffle the data
            augment: Whether to apply augmentation

        Returns:
            TensorFlow dataset
        """
        dataset = tf.data.Dataset.from_tensor_slices((X, y))

        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(X))

        if augment:
            # Define augmentation function
            def augment_fn(image, label):
                image = tf.image.random_flip_left_right(image)
                image = tf.image.random_brightness(image, 0.1)
                image = tf.image.random_contrast(image, 0.9, 1.1)
                return image, label

            dataset = dataset.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    @staticmethod
    def balance_dataset(X, y, strategy='oversample'):
        """
        Balance imbalanced dataset

        Args:
            X: Image data
            y: Labels
            strategy: Balancing strategy ('oversample' or 'undersample')

        Returns:
            Balanced X, y
        """
        from collections import Counter

        class_counts = Counter(y.argmax(axis=1) if len(y.shape) > 1 else y)
        print(f"Original class distribution: {class_counts}")

        if strategy == 'oversample':
            max_count = max(class_counts.values())
            X_balanced = []
            y_balanced = []

            for class_idx in class_counts.keys():
                if len(y.shape) > 1:
                    class_mask = y.argmax(axis=1) == class_idx
                else:
                    class_mask = y == class_idx

                X_class = X[class_mask]
                y_class = y[class_mask]

                # Oversample minority class
                n_samples = max_count - len(X_class)
                if n_samples > 0:
                    indices = np.random.choice(len(X_class), n_samples, replace=True)
                    X_class = np.concatenate([X_class, X_class[indices]])
                    y_class = np.concatenate([y_class, y_class[indices]])

                X_balanced.append(X_class)
                y_balanced.append(y_class)

            X_balanced = np.concatenate(X_balanced)
            y_balanced = np.concatenate(y_balanced)

            # Shuffle
            shuffle_idx = np.random.permutation(len(X_balanced))
            X_balanced = X_balanced[shuffle_idx]
            y_balanced = y_balanced[shuffle_idx]

            print(f"Balanced dataset size: {len(X_balanced)}")
            return X_balanced, y_balanced

        return X, y
