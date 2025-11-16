from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import logging
from datetime import datetime

from model import get_model, models

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Disease Detection API",
    description="Medical image analysis API for disease detection using deep learning",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store prediction history
prediction_history = []

class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    all_predictions: dict
    model_type: str
    requires_attention: bool
    timestamp: str

class ModelInfo(BaseModel):
    model_type: str
    classes: List[str]
    input_shape: tuple
    total_params: int

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Disease Detection API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/api/health",
            "predict": "/api/predict",
            "models": "/api/models",
            "history": "/api/history"
        }
    }

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": len(models)
    }

@app.post("/api/predict", response_model=PredictionResponse)
async def predict_disease(
    file: UploadFile = File(...),
    model_type: str = Form(default="general")
):
    """
    Predict disease from medical image
    
    Parameters:
    - file: Medical image file (X-ray, MRI, retinal scan, etc.)
    - model_type: Type of model to use (general, chest_xray, retinopathy, skin_cancer)
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="File must be an image"
            )
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Get appropriate model
        model = get_model(model_type)
        
        # Make prediction
        logger.info(f"Making prediction with {model_type} model")
        result = model.predict(image_bytes)
        
        # Add timestamp
        result["timestamp"] = datetime.now().isoformat()
        
        # Store in history
        prediction_history.append({
            "filename": file.filename,
            "result": result
        })
        
        # Keep only last 50 predictions
        if len(prediction_history) > 50:
            prediction_history.pop(0)
        
        logger.info(f"Prediction: {result['predicted_class']} ({result['confidence']:.2%})")
        
        return result
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/api/models")
async def get_models():
    """Get information about available models"""
    model_info = {}
    for model_type, model in models.items():
        model_info[model_type] = model.get_model_info()
    
    return {
        "available_models": list(models.keys()),
        "model_details": model_info
    }

@app.get("/api/history")
async def get_history():
    """Get prediction history"""
    return {
        "total_predictions": len(prediction_history),
        "history": prediction_history[-10:]  # Return last 10
    }

@app.delete("/api/history")
async def clear_history():
    """Clear prediction history"""
    prediction_history.clear()
    return {"message": "History cleared"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
