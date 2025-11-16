"""
Inference Module for Medical Image Disease Detection
Performs predictions on new medical images
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
from PIL import Image
import matplotlib.pyplot as plt

from utils.data_preprocessing import MedicalImagePreprocessor


class DiseasePredictor:
    """
    Predictor class for medical image disease detection
    """

    def __init__(self, model_path, config_path=None, class_names=None):
        """
        Initialize predictor with trained model

        Args:
            model_path: Path to saved model
            config_path: Path to configuration file (optional)
            class_names: List of class names (optional)
        """
        self.model_path = model_path
        self.model = None
        self.config = {}
        self.class_names = class_names
        self.preprocessor = None

        # Load model
        self.load_model()

        # Load configuration if available
        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
        elif class_names is None:
            # Default class names
            self.class_names = ['Normal', 'Disease']

        # Initialize preprocessor
        input_shape = self.config.get('input_shape', (224, 224, 3))
        self.preprocessor = MedicalImagePreprocessor(
            target_size=input_shape[:2],
            normalize=True,
            augment=False
        )

    def load_model(self):
        """
        Load the trained model
        """
        try:
            self.model = keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            raise ValueError(f"Failed to load model: {e}")

    def load_config(self, config_path):
        """
        Load configuration from file

        Args:
            config_path: Path to configuration JSON file
        """
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        if 'class_names' in self.config:
            self.class_names = self.config['class_names']
            print(f"Loaded class names: {self.class_names}")

    def predict_single_image(self, image_path, return_probabilities=False):
        """
        Predict disease for a single image

        Args:
            image_path: Path to the image file
            return_probabilities: Whether to return class probabilities

        Returns:
            Prediction result (class name or probabilities)
        """
        # Preprocess image
        image = self.preprocessor.prepare_image_for_prediction(image_path)

        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # Make prediction
        predictions = self.model.predict(image, verbose=0)

        if return_probabilities:
            if len(predictions[0]) == 1:
                # Binary classification
                prob_disease = predictions[0][0]
                prob_normal = 1 - prob_disease
                return {
                    self.class_names[0]: float(prob_normal),
                    self.class_names[1]: float(prob_disease)
                }
            else:
                # Multi-class classification
                probs = {}
                for i, class_name in enumerate(self.class_names):
                    probs[class_name] = float(predictions[0][i])
                return probs
        else:
            # Return predicted class
            if len(predictions[0]) == 1:
                # Binary classification
                predicted_class_idx = 1 if predictions[0][0] > 0.5 else 0
            else:
                # Multi-class classification
                predicted_class_idx = np.argmax(predictions[0])

            predicted_class = self.class_names[predicted_class_idx]
            confidence = float(predictions[0][predicted_class_idx]) if len(predictions[0]) > 1 else \
                        float(predictions[0][0] if predicted_class_idx == 1 else 1 - predictions[0][0])

            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'class_index': predicted_class_idx
            }

    def predict_batch(self, image_paths):
        """
        Predict diseases for multiple images

        Args:
            image_paths: List of image file paths

        Returns:
            List of prediction results
        """
        results = []

        for image_path in image_paths:
            try:
                result = self.predict_single_image(image_path)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })

        return results

    def predict_and_visualize(self, image_path, save_path=None):
        """
        Predict disease and visualize result

        Args:
            image_path: Path to the image
            save_path: Path to save visualization (optional)

        Returns:
            Prediction result
        """
        # Get prediction with probabilities
        probabilities = self.predict_single_image(image_path, return_probabilities=True)

        # Get main prediction
        prediction = self.predict_single_image(image_path)

        # Load and display image
        img = Image.open(image_path)

        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Display image
        axes[0].imshow(img)
        axes[0].axis('off')
        axes[0].set_title(f"Predicted: {prediction['predicted_class']}\n"
                         f"Confidence: {prediction['confidence']:.2%}",
                         fontsize=12, fontweight='bold')

        # Display probabilities
        classes = list(probabilities.keys())
        probs = list(probabilities.values())

        colors = ['green' if p == max(probs) else 'gray' for p in probs]
        axes[1].barh(classes, probs, color=colors, alpha=0.7)
        axes[1].set_xlabel('Probability', fontsize=11)
        axes[1].set_title('Class Probabilities', fontsize=12, fontweight='bold')
        axes[1].set_xlim([0, 1])

        # Add percentage labels on bars
        for i, (class_name, prob) in enumerate(probabilities.items()):
            axes[1].text(prob + 0.02, i, f'{prob:.2%}', va='center', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()

        plt.close()

        return prediction

    def generate_heatmap(self, image_path, save_path=None, layer_name=None):
        """
        Generate Grad-CAM heatmap to visualize important regions

        Args:
            image_path: Path to the image
            save_path: Path to save heatmap
            layer_name: Name of the layer to visualize (default: last conv layer)

        Returns:
            Heatmap array
        """
        # Preprocess image
        image = self.preprocessor.prepare_image_for_prediction(image_path)

        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # Find last convolutional layer if not specified
        if layer_name is None:
            for layer in reversed(self.model.layers):
                if len(layer.output_shape) == 4:  # Conv layer
                    layer_name = layer.name
                    break

        if layer_name is None:
            print("No convolutional layer found for heatmap generation")
            return None

        # Create gradient model
        grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(layer_name).output, self.model.output]
        )

        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(image)
            class_idx = tf.argmax(predictions[0])
            loss = predictions[:, class_idx]

        # Get gradients
        grads = tape.gradient(loss, conv_outputs)

        # Compute weights
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight the feature maps
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Normalize heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        heatmap = heatmap.numpy()

        # Load original image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

        # Convert heatmap to RGB
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Superimpose heatmap on image
        superimposed = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)

        # Visualize
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(img)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(heatmap_resized, cmap='jet')
        axes[1].set_title('Attention Heatmap')
        axes[1].axis('off')

        axes[2].imshow(superimposed)
        axes[2].set_title('Superimposed')
        axes[2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Heatmap saved to {save_path}")
        else:
            plt.show()

        plt.close()

        return heatmap


def main():
    """
    Main function for running predictions
    """
    import argparse

    parser = argparse.ArgumentParser(description='Medical Image Disease Detection - Inference')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--visualize', action='store_true', help='Visualize prediction')
    parser.add_argument('--heatmap', action='store_true', help='Generate attention heatmap')
    parser.add_argument('--output', type=str, help='Path to save output')

    args = parser.parse_args()

    # Initialize predictor
    predictor = DiseasePredictor(
        model_path=args.model,
        config_path=args.config
    )

    # Make prediction
    if args.visualize:
        result = predictor.predict_and_visualize(
            args.image,
            save_path=args.output
        )
    else:
        result = predictor.predict_single_image(args.image)

    print("\nPrediction Result:")
    print(f"Image: {args.image}")
    print(f"Predicted Class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")

    # Generate heatmap if requested
    if args.heatmap:
        heatmap_path = args.output.replace('.png', '_heatmap.png') if args.output else 'heatmap.png'
        predictor.generate_heatmap(args.image, save_path=heatmap_path)


if __name__ == '__main__':
    main()
