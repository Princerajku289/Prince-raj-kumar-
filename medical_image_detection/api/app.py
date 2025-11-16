"""
Flask API for Medical Image Disease Detection
Provides REST endpoints for image upload and prediction
"""

import os
import sys
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from werkzeug.utils import secure_filename
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from predict import DiseasePredictor


# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'tif', 'tiff'}

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global predictor instance
predictor = None


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def initialize_predictor(model_path, config_path=None):
    """Initialize the disease predictor"""
    global predictor
    try:
        predictor = DiseasePredictor(
            model_path=model_path,
            config_path=config_path
        )
        print(f"Predictor initialized with model: {model_path}")
        return True
    except Exception as e:
        print(f"Error initializing predictor: {e}")
        return False


# HTML Template for simple web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Medical Image Disease Detection</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            padding: 40px;
            max-width: 600px;
            width: 100%;
        }
        h1 {
            color: #667eea;
            text-align: center;
            margin-bottom: 10px;
            font-size: 28px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 14px;
        }
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            background: #f8f9ff;
        }
        .upload-area:hover {
            border-color: #764ba2;
            background: #f0f2ff;
        }
        .upload-area.dragover {
            border-color: #764ba2;
            background: #e8ebff;
        }
        input[type="file"] {
            display: none;
        }
        .upload-icon {
            font-size: 48px;
            color: #667eea;
            margin-bottom: 10px;
        }
        .upload-text {
            color: #666;
            margin-bottom: 10px;
        }
        .file-info {
            margin-top: 20px;
            padding: 15px;
            background: #e8f5e9;
            border-radius: 10px;
            display: none;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            border-radius: 25px;
            font-size: 16px;
            cursor: pointer;
            width: 100%;
            margin-top: 20px;
            transition: transform 0.2s ease;
            font-weight: bold;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
        }
        .result {
            margin-top: 30px;
            padding: 25px;
            background: #f8f9ff;
            border-radius: 15px;
            display: none;
        }
        .result h2 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 22px;
        }
        .prediction {
            font-size: 24px;
            font-weight: bold;
            margin: 15px 0;
            padding: 15px;
            border-radius: 10px;
        }
        .prediction.normal {
            background: #e8f5e9;
            color: #2e7d32;
        }
        .prediction.disease {
            background: #ffebee;
            color: #c62828;
        }
        .confidence {
            font-size: 18px;
            color: #666;
            margin-top: 10px;
        }
        .progress {
            width: 100%;
            height: 4px;
            background: #e0e0e0;
            border-radius: 2px;
            overflow: hidden;
            display: none;
            margin-top: 20px;
        }
        .progress-bar {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            width: 0%;
            animation: progress 2s ease-in-out infinite;
        }
        @keyframes progress {
            0% { width: 0%; }
            50% { width: 70%; }
            100% { width: 100%; }
        }
        .error {
            background: #ffebee;
            color: #c62828;
            padding: 15px;
            border-radius: 10px;
            margin-top: 20px;
            display: none;
        }
        .preview-image {
            max-width: 100%;
            max-height: 300px;
            border-radius: 10px;
            margin-top: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>AI Medical Image Analysis</h1>
        <p class="subtitle">Upload a medical image for disease detection</p>

        <div class="upload-area" id="uploadArea">
            <div class="upload-icon">📁</div>
            <div class="upload-text">Click to browse or drag and drop</div>
            <div style="font-size: 12px; color: #999;">Supported formats: JPG, PNG, TIFF, DICOM</div>
            <input type="file" id="fileInput" accept=".jpg,.jpeg,.png,.dcm,.tif,.tiff">
        </div>

        <div class="file-info" id="fileInfo">
            <strong>Selected file:</strong> <span id="fileName"></span>
            <img id="preview" class="preview-image" style="display:none;">
        </div>

        <button class="btn" id="predictBtn" disabled>Analyze Image</button>

        <div class="progress" id="progress">
            <div class="progress-bar"></div>
        </div>

        <div class="error" id="error"></div>

        <div class="result" id="result">
            <h2>Analysis Result</h2>
            <div class="prediction" id="prediction"></div>
            <div class="confidence" id="confidence"></div>
        </div>
    </div>

    <script>
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const fileInfo = document.getElementById('fileInfo');
        const fileName = document.getElementById('fileName');
        const predictBtn = document.getElementById('predictBtn');
        const result = document.getElementById('result');
        const prediction = document.getElementById('prediction');
        const confidence = document.getElementById('confidence');
        const progress = document.getElementById('progress');
        const error = document.getElementById('error');
        const preview = document.getElementById('preview');

        let selectedFile = null;

        // Click to upload
        uploadArea.addEventListener('click', () => fileInput.click());

        // Drag and drop
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0]);
            }
        });

        // File input change
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        function handleFile(file) {
            selectedFile = file;
            fileName.textContent = file.name;
            fileInfo.style.display = 'block';
            predictBtn.disabled = false;
            result.style.display = 'none';
            error.style.display = 'none';

            // Show image preview
            const reader = new FileReader();
            reader.onload = (e) => {
                preview.src = e.target.result;
                preview.style.display = 'block';
            };
            reader.readAsDataURL(file);
        }

        // Predict button
        predictBtn.addEventListener('click', async () => {
            if (!selectedFile) return;

            const formData = new FormData();
            formData.append('file', selectedFile);

            predictBtn.disabled = true;
            progress.style.display = 'block';
            result.style.display = 'none';
            error.style.display = 'none';

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                if (data.error) {
                    throw new Error(data.error);
                }

                // Display result
                prediction.textContent = data.predicted_class;
                prediction.className = 'prediction ' +
                    (data.predicted_class.toLowerCase().includes('normal') ? 'normal' : 'disease');
                confidence.textContent = `Confidence: ${(data.confidence * 100).toFixed(2)}%`;
                result.style.display = 'block';

            } catch (err) {
                error.textContent = 'Error: ' + err.message;
                error.style.display = 'block';
            } finally {
                progress.style.display = 'none';
                predictBtn.disabled = false;
            }
        });
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    """Serve the web interface"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict disease from uploaded image

    Returns:
        JSON response with prediction results
    """
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500

    # Check if file is present
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']

    # Check if filename is empty
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Check if file type is allowed
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Make prediction
        result = predictor.predict_single_image(filepath)

        # Get probabilities
        probabilities = predictor.predict_single_image(filepath, return_probabilities=True)

        # Clean up uploaded file
        os.remove(filepath)

        # Return result
        return jsonify({
            'predicted_class': result['predicted_class'],
            'confidence': result['confidence'],
            'class_index': result['class_index'],
            'probabilities': probabilities
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """
    Predict diseases for multiple images

    Returns:
        JSON response with batch prediction results
    """
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500

    # Check if files are present
    if 'files' not in request.files:
        return jsonify({'error': 'No files provided'}), 400

    files = request.files.getlist('files')

    if len(files) == 0:
        return jsonify({'error': 'No files selected'}), 400

    try:
        results = []

        for file in files:
            if file and allowed_file(file.filename):
                # Save file
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)

                # Predict
                result = predictor.predict_single_image(filepath)
                result['filename'] = filename
                results.append(result)

                # Clean up
                os.remove(filepath)

        return jsonify({
            'results': results,
            'total': len(results)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/model_info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500

    return jsonify({
        'class_names': predictor.class_names,
        'input_shape': predictor.config.get('input_shape', 'Unknown'),
        'architecture': predictor.config.get('architecture', 'Unknown'),
        'num_classes': len(predictor.class_names)
    })


def main():
    """Main function to run the Flask app"""
    import argparse

    parser = argparse.ArgumentParser(description='Medical Image Detection API')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host address')
    parser.add_argument('--port', type=int, default=5000, help='Port number')

    args = parser.parse_args()

    # Initialize predictor
    if initialize_predictor(args.model, args.config):
        print(f"\nStarting Medical Image Detection API...")
        print(f"Model: {args.model}")
        print(f"Server: http://{args.host}:{args.port}")
        print(f"\nAvailable endpoints:")
        print(f"  - Web Interface: http://{args.host}:{args.port}/")
        print(f"  - Health Check: http://{args.host}:{args.port}/health")
        print(f"  - Predict: POST http://{args.host}:{args.port}/predict")
        print(f"  - Model Info: http://{args.host}:{args.port}/model_info")
        print(f"\nPress Ctrl+C to stop\n")

        app.run(host=args.host, port=args.port, debug=False)
    else:
        print("Failed to initialize predictor. Please check the model path.")


if __name__ == '__main__':
    main()
