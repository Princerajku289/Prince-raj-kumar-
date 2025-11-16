"""
Example Usage Scripts for Medical Image Detection System
Demonstrates various functionalities
"""

import os
import sys
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def example_1_train_custom_model():
    """
    Example 1: Train a custom CNN model
    """
    print("\n" + "=" * 80)
    print("Example 1: Training a Custom CNN Model")
    print("=" * 80)

    from train import MedicalImageTrainer

    config = {
        'input_shape': (224, 224, 3),
        'num_classes': 2,
        'architecture': 'custom',
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 10,  # Small number for demo
        'augment': True,
        'validation_split': 0.2,
    }

    trainer = MedicalImageTrainer(config)

    # Note: Replace with your actual data directory
    data_dir = 'data/train'

    if os.path.exists(data_dir):
        train_gen, val_gen, class_names = trainer.prepare_data(data_dir)
        trainer.build_model()
        history = trainer.train(train_gen, val_gen)
        trainer.plot_training_history()
        trainer.save_config()
        print("\nModel trained successfully!")
    else:
        print(f"\nData directory '{data_dir}' not found.")
        print("Please prepare your data first.")


def example_2_transfer_learning():
    """
    Example 2: Use transfer learning with ResNet50
    """
    print("\n" + "=" * 80)
    print("Example 2: Transfer Learning with ResNet50")
    print("=" * 80)

    from train import MedicalImageTrainer

    config = {
        'input_shape': (224, 224, 3),
        'num_classes': 3,  # Multi-class example
        'architecture': 'resnet50',
        'weights': 'imagenet',
        'learning_rate': 0.0001,  # Lower LR for fine-tuning
        'batch_size': 16,
        'epochs': 20,
        'augment': True,
    }

    trainer = MedicalImageTrainer(config)
    print("\nTransfer learning model configured.")
    print("Architecture: ResNet50 with ImageNet weights")


def example_3_single_prediction():
    """
    Example 3: Make prediction on a single image
    """
    print("\n" + "=" * 80)
    print("Example 3: Single Image Prediction")
    print("=" * 80)

    from predict import DiseasePredictor

    model_path = 'saved_models/best_model.h5'
    config_path = 'saved_models/config.json'
    image_path = 'data/sample_images/test_image.jpg'

    if os.path.exists(model_path):
        predictor = DiseasePredictor(model_path, config_path)

        if os.path.exists(image_path):
            result = predictor.predict_single_image(image_path)
            print(f"\nImage: {image_path}")
            print(f"Predicted Class: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']:.2%}")

            # Get probabilities
            probs = predictor.predict_single_image(image_path, return_probabilities=True)
            print("\nClass Probabilities:")
            for class_name, prob in probs.items():
                print(f"  {class_name}: {prob:.2%}")
        else:
            print(f"\nImage file not found: {image_path}")
    else:
        print(f"\nModel file not found: {model_path}")


def example_4_batch_prediction():
    """
    Example 4: Batch prediction on multiple images
    """
    print("\n" + "=" * 80)
    print("Example 4: Batch Image Prediction")
    print("=" * 80)

    from predict import DiseasePredictor

    model_path = 'saved_models/best_model.h5'
    images_dir = 'data/sample_images/'

    if os.path.exists(model_path) and os.path.exists(images_dir):
        predictor = DiseasePredictor(model_path)

        image_paths = [
            os.path.join(images_dir, f) for f in os.listdir(images_dir)
            if f.endswith(('.jpg', '.png', '.jpeg'))
        ]

        if image_paths:
            results = predictor.predict_batch(image_paths)

            print(f"\nProcessed {len(results)} images:")
            for result in results:
                if 'error' not in result:
                    print(f"\n{os.path.basename(result['image_path'])}:")
                    print(f"  Predicted: {result['predicted_class']}")
                    print(f"  Confidence: {result['confidence']:.2%}")
        else:
            print("No images found in directory")
    else:
        print("Model or images directory not found")


def example_5_visualize_prediction():
    """
    Example 5: Visualize prediction with probabilities
    """
    print("\n" + "=" * 80)
    print("Example 5: Visualize Prediction")
    print("=" * 80)

    from predict import DiseasePredictor

    model_path = 'saved_models/best_model.h5'
    image_path = 'data/sample_images/test_image.jpg'

    if os.path.exists(model_path) and os.path.exists(image_path):
        predictor = DiseasePredictor(model_path)
        result = predictor.predict_and_visualize(
            image_path,
            save_path='prediction_visualization.png'
        )
        print("\nVisualization saved to: prediction_visualization.png")
    else:
        print("Model or image file not found")


def example_6_generate_heatmap():
    """
    Example 6: Generate Grad-CAM heatmap
    """
    print("\n" + "=" * 80)
    print("Example 6: Generate Attention Heatmap")
    print("=" * 80)

    from predict import DiseasePredictor

    model_path = 'saved_models/best_model.h5'
    image_path = 'data/sample_images/test_image.jpg'

    if os.path.exists(model_path) and os.path.exists(image_path):
        predictor = DiseasePredictor(model_path)
        heatmap = predictor.generate_heatmap(
            image_path,
            save_path='attention_heatmap.png'
        )
        print("\nHeatmap saved to: attention_heatmap.png")
        print("This shows which regions the model focuses on for prediction")
    else:
        print("Model or image file not found")


def example_7_custom_preprocessing():
    """
    Example 7: Custom image preprocessing
    """
    print("\n" + "=" * 80)
    print("Example 7: Custom Image Preprocessing")
    print("=" * 80)

    from utils.data_preprocessing import MedicalImagePreprocessor

    preprocessor = MedicalImagePreprocessor(
        target_size=(224, 224),
        normalize=True,
        augment=False
    )

    image_path = 'data/sample_images/test_image.jpg'

    if os.path.exists(image_path):
        # Load and preprocess
        image = preprocessor.preprocess_image(image_path)
        print(f"\nOriginal image: {image_path}")
        print(f"Preprocessed shape: {image.shape}")
        print(f"Value range: [{image.min():.3f}, {image.max():.3f}]")

        # Apply CLAHE enhancement
        enhanced = preprocessor.apply_clahe(image)
        print(f"\nCLAHE enhanced shape: {enhanced.shape}")
        print("CLAHE improves contrast for better feature detection")
    else:
        print(f"Image file not found: {image_path}")


def example_8_data_augmentation():
    """
    Example 8: Data augmentation demonstration
    """
    print("\n" + "=" * 80)
    print("Example 8: Data Augmentation")
    print("=" * 80)

    from utils.data_preprocessing import MedicalImagePreprocessor

    preprocessor = MedicalImagePreprocessor(
        target_size=(224, 224),
        normalize=True,
        augment=True
    )

    # Create augmentation generator
    datagen = preprocessor.create_augmentation_generator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )

    print("\nData augmentation configured with:")
    print("  - Rotation: ±20°")
    print("  - Horizontal/Vertical shifts: 10%")
    print("  - Zoom: 10%")
    print("  - Horizontal flip: Yes")
    print("  - Brightness variation: 80-120%")
    print("\nThis helps prevent overfitting and improves model generalization")


def example_9_model_comparison():
    """
    Example 9: Compare different architectures
    """
    print("\n" + "=" * 80)
    print("Example 9: Model Architecture Comparison")
    print("=" * 80)

    from models.cnn_model import MedicalImageCNN

    architectures = ['custom', 'vgg16', 'resnet50', 'efficientnet']

    for arch in architectures:
        print(f"\n{arch.upper()}:")
        model_builder = MedicalImageCNN(
            input_shape=(224, 224, 3),
            num_classes=2,
            architecture=arch,
            weights='imagenet' if arch != 'custom' else None
        )

        model = model_builder.build_model()
        total_params = model.count_params()
        trainable_params = sum([np.prod(var.shape) for var in model.trainable_weights])

        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")


def example_10_evaluate_model():
    """
    Example 10: Evaluate trained model
    """
    print("\n" + "=" * 80)
    print("Example 10: Model Evaluation")
    print("=" * 80)

    from train import MedicalImageTrainer
    from utils.data_preprocessing import MedicalImagePreprocessor

    model_path = 'saved_models/best_model.h5'
    test_dir = 'data/test'

    if os.path.exists(model_path) and os.path.exists(test_dir):
        config = {
            'input_shape': (224, 224, 3),
            'num_classes': 2,
            'batch_size': 32,
        }

        trainer = MedicalImageTrainer(config)

        # Load model
        from tensorflow import keras
        trainer.model = keras.models.load_model(model_path)

        # Prepare test data
        preprocessor = MedicalImagePreprocessor(
            target_size=(224, 224),
            normalize=True,
            augment=False
        )

        test_gen, _, _ = preprocessor.load_dataset_from_directory(
            data_dir=test_dir,
            batch_size=32,
            validation_split=0.0
        )

        # Evaluate
        metrics = trainer.evaluate(test_gen)
        print("\nTest Set Performance:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    else:
        print("Model or test directory not found")


def main():
    """
    Main function to run examples
    """
    print("\n" + "=" * 80)
    print("Medical Image Disease Detection - Example Usage")
    print("=" * 80)

    examples = {
        '1': ('Train Custom Model', example_1_train_custom_model),
        '2': ('Transfer Learning', example_2_transfer_learning),
        '3': ('Single Prediction', example_3_single_prediction),
        '4': ('Batch Prediction', example_4_batch_prediction),
        '5': ('Visualize Prediction', example_5_visualize_prediction),
        '6': ('Generate Heatmap', example_6_generate_heatmap),
        '7': ('Custom Preprocessing', example_7_custom_preprocessing),
        '8': ('Data Augmentation', example_8_data_augmentation),
        '9': ('Model Comparison', example_9_model_comparison),
        '10': ('Evaluate Model', example_10_evaluate_model),
    }

    print("\nAvailable Examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")

    print("\n  all. Run all examples")
    print("  q. Quit")

    choice = input("\nSelect an example (1-10, all, or q): ").strip()

    if choice == 'q':
        print("Goodbye!")
        return
    elif choice == 'all':
        for key, (name, func) in examples.items():
            try:
                func()
            except Exception as e:
                print(f"\nError in {name}: {e}")
    elif choice in examples:
        try:
            examples[choice][1]()
        except Exception as e:
            print(f"\nError: {e}")
    else:
        print("Invalid choice!")


if __name__ == '__main__':
    main()
