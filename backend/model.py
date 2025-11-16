import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from PIL import Image
import io
from typing import Dict, Tuple

class DiseaseDetectionModel:
    def __init__(self, model_type: str = "general"):
        self.model_type = model_type
        self.model = None
        self.class_names = self._get_class_names()
        self.input_shape = (224, 224, 3)
        self._build_model()
    
    def _get_class_names(self) -> list:
        """Define disease classes based on model type"""
        if self.model_type == "chest_xray":
            return ["Normal", "Pneumonia", "COVID-19", "Tuberculosis"]
        elif self.model_type == "retinopathy":
            return ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
        elif self.model_type == "skin_cancer":
            return ["Benign", "Malignant Melanoma", "Basal Cell Carcinoma"]
        else:
            return ["Normal", "Abnormal - Requires Medical Attention"]
    
    def _build_model(self):
        """Build CNN model using transfer learning with ResNet50"""
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model layers
        for layer in base_model.layers[:-10]:
            layer.trainable = False
        
        # Add custom classification layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        predictions = Dense(len(self.class_names), activation='softmax')(x)
        
        self.model = Model(inputs=base_model.input, outputs=predictions)
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Preprocess image for model input"""
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input shape
        image = image.resize((self.input_shape[0], self.input_shape[1]))
        
        # Convert to array and normalize
        img_array = np.array(image)
        img_array = img_array.astype('float32') / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        # Apply ImageNet preprocessing
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array * 255.0)
        
        return img_array
    
    def predict(self, image_bytes: bytes) -> Dict:
        """Make prediction on input image"""
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_bytes)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get top prediction
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get all class probabilities
            class_probabilities = {
                self.class_names[i]: float(predictions[0][i])
                for i in range(len(self.class_names))
            }
            
            # Sort by confidence
            sorted_predictions = sorted(
                class_probabilities.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            return {
                "predicted_class": self.class_names[predicted_class_idx],
                "confidence": confidence,
                "all_predictions": dict(sorted_predictions),
                "model_type": self.model_type,
                "requires_attention": confidence > 0.7 and predicted_class_idx != 0
            }
        
        except Exception as e:
            raise Exception(f"Prediction error: {str(e)}")
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            "model_type": self.model_type,
            "classes": self.class_names,
            "input_shape": self.input_shape,
            "total_params": self.model.count_params() if self.model else 0
        }

# Initialize models
models = {
    "general": DiseaseDetectionModel("general"),
    "chest_xray": DiseaseDetectionModel("chest_xray"),
    "retinopathy": DiseaseDetectionModel("retinopathy"),
    "skin_cancer": DiseaseDetectionModel("skin_cancer")
}

def get_model(model_type: str = "general") -> DiseaseDetectionModel:
    """Get model instance by type"""
    return models.get(model_type, models["general"])
