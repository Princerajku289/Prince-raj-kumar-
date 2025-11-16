import React, { useState } from 'react';
import ImageUpload from './components/ImageUpload';
import PredictionResults from './components/PredictionResults';
import ModelSelector from './components/ModelSelector';
import Header from './components/Header';
import Statistics from './components/Statistics';

function App() {
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [selectedModel, setSelectedModel] = useState('general');
  const [history, setHistory] = useState([]);

  const handlePrediction = (result) => {
    setPrediction(result);
    setHistory(prev => [result, ...prev].slice(0, 10));
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-indigo-50">
      <Header />
      
      <main className="container mx-auto px-4 py-8 max-w-7xl">
        {/* Model Selector */}
        <ModelSelector 
          selectedModel={selectedModel}
          onModelChange={setSelectedModel}
        />

        {/* Main Content Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mt-8">
          {/* Left Column - Upload */}
          <div className="space-y-6">
            <ImageUpload
              selectedModel={selectedModel}
              onPrediction={handlePrediction}
              loading={loading}
              setLoading={setLoading}
            />
            
            {history.length > 0 && (
              <Statistics history={history} />
            )}
          </div>

          {/* Right Column - Results */}
          <div>
            <PredictionResults 
              prediction={prediction}
              loading={loading}
            />
          </div>
        </div>

        {/* Information Section */}
        <div className="mt-12 bg-white rounded-2xl shadow-lg p-8">
          <h2 className="text-2xl font-bold text-gray-800 mb-4">About AI Disease Detection</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="space-y-2">
              <div className="w-12 h-12 bg-blue-100 rounded-lg flex items-center justify-center mb-3">
                <svg className="w-6 h-6 text-blue-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <h3 className="font-semibold text-gray-800">High Accuracy</h3>
              <p className="text-sm text-gray-600">
                Our AI models are trained on thousands of medical images to provide accurate disease detection.
              </p>
            </div>
            
            <div className="space-y-2">
              <div className="w-12 h-12 bg-green-100 rounded-lg flex items-center justify-center mb-3">
                <svg className="w-6 h-6 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                </svg>
              </div>
              <h3 className="font-semibold text-gray-800">Fast Results</h3>
              <p className="text-sm text-gray-600">
                Get instant analysis results within seconds of uploading your medical images.
              </p>
            </div>
            
            <div className="space-y-2">
              <div className="w-12 h-12 bg-purple-100 rounded-lg flex items-center justify-center mb-3">
                <svg className="w-6 h-6 text-purple-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 6V4m0 2a2 2 0 100 4m0-4a2 2 0 110 4m-6 8a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4m6 6v10m6-2a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4" />
                </svg>
              </div>
              <h3 className="font-semibold text-gray-800">Multiple Models</h3>
              <p className="text-sm text-gray-600">
                Choose from specialized models for chest X-rays, retinopathy, skin cancer, and more.
              </p>
            </div>
          </div>
          
          <div className="mt-6 p-4 bg-yellow-50 border border-yellow-200 rounded-lg">
            <p className="text-sm text-yellow-800">
              <strong>Disclaimer:</strong> This tool is for educational and research purposes only. 
              Always consult with qualified healthcare professionals for medical diagnosis and treatment.
            </p>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="bg-gray-800 text-white py-6 mt-16">
        <div className="container mx-auto px-4 text-center">
          <p className="text-sm">
            AI-Powered Disease Detection System | Built with TensorFlow, FastAPI, and React
          </p>
          <p className="text-xs text-gray-400 mt-2">
            © 2025 Medical AI Research Project
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
