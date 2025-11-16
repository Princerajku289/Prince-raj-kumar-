import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell } from 'recharts';

function PredictionResults({ prediction, loading }) {
  if (loading) {
    return (
      <div className="bg-white rounded-2xl shadow-lg p-6">
        <h2 className="text-xl font-bold text-gray-800 mb-4">Analysis Results</h2>
        <div className="flex items-center justify-center h-64">
          <div className="text-center">
            <svg className="animate-spin h-12 w-12 text-blue-600 mx-auto mb-4" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
            </svg>
            <p className="text-gray-600">Analyzing medical image...</p>
          </div>
        </div>
      </div>
    );
  }

  if (!prediction) {
    return (
      <div className="bg-white rounded-2xl shadow-lg p-6">
        <h2 className="text-xl font-bold text-gray-800 mb-4">Analysis Results</h2>
        <div className="flex items-center justify-center h-64">
          <div className="text-center text-gray-400">
            <svg className="w-16 h-16 mx-auto mb-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
            </svg>
            <p>Upload an image to see analysis results</p>
          </div>
        </div>
      </div>
    );
  }

  const chartData = Object.entries(prediction.all_predictions).map(([name, value]) => ({
    name,
    confidence: (value * 100).toFixed(1),
    value: value * 100
  }));

  const getStatusColor = () => {
    if (prediction.requires_attention) {
      return 'bg-red-50 border-red-200';
    }
    return 'bg-green-50 border-green-200';
  };

  const getStatusIcon = () => {
    if (prediction.requires_attention) {
      return (
        <svg className="w-6 h-6 text-red-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
        </svg>
      );
    }
    return (
      <svg className="w-6 h-6 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
      </svg>
    );
  };

  return (
    <div className="bg-white rounded-2xl shadow-lg p-6">
      <h2 className="text-xl font-bold text-gray-800 mb-4">Analysis Results</h2>
      
      {/* Main Prediction */}
      <div className={`p-6 rounded-xl border-2 mb-6 ${getStatusColor()}`}>
        <div className="flex items-start space-x-4">
          <div className="flex-shrink-0">
            {getStatusIcon()}
          </div>
          <div className="flex-1">
            <h3 className="text-lg font-semibold text-gray-800 mb-2">
              {prediction.predicted_class}
            </h3>
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-sm text-gray-600">Confidence</span>
                <span className="text-lg font-bold text-gray-800">
                  {(prediction.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="w-full bg-gray-200 rounded-full h-3">
                <div
                  className={`h-3 rounded-full transition-all duration-500 ${
                    prediction.requires_attention ? 'bg-red-500' : 'bg-green-500'
                  }`}
                  style={{ width: `${prediction.confidence * 100}%` }}
                />
              </div>
            </div>
          </div>
        </div>
        
        {prediction.requires_attention && (
          <div className="mt-4 pt-4 border-t border-red-200">
            <p className="text-sm text-red-700 font-medium">
              ⚠️ This result suggests potential abnormality. Please consult a healthcare professional.
            </p>
          </div>
        )}
      </div>

      {/* Detailed Predictions Chart */}
      <div className="mb-6">
        <h3 className="text-sm font-semibold text-gray-700 mb-3">Detailed Analysis</h3>
        <ResponsiveContainer width="100%" height={250}>
          <BarChart data={chartData} layout="vertical">
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis type="number" domain={[0, 100]} stroke="#6b7280" />
            <YAxis type="category" dataKey="name" width={150} stroke="#6b7280" />
            <Tooltip 
              formatter={(value) => `${value}%`}
              contentStyle={{ backgroundColor: '#fff', border: '1px solid #e5e7eb', borderRadius: '8px' }}
            />
            <Bar dataKey="value" radius={[0, 8, 8, 0]}>
              {chartData.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={index === 0 ? '#3b82f6' : '#94a3b8'} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* All Predictions List */}
      <div>
        <h3 className="text-sm font-semibold text-gray-700 mb-3">All Predictions</h3>
        <div className="space-y-2">
          {Object.entries(prediction.all_predictions).map(([className, confidence], index) => (
            <div key={className} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
              <div className="flex items-center space-x-3">
                <span className={`w-8 h-8 rounded-full flex items-center justify-center text-sm font-semibold ${
                  index === 0 ? 'bg-blue-100 text-blue-600' : 'bg-gray-200 text-gray-600'
                }`}>
                  {index + 1}
                </span>
                <span className="text-sm font-medium text-gray-700">{className}</span>
              </div>
              <span className="text-sm font-semibold text-gray-800">
                {(confidence * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Metadata */}
      <div className="mt-6 pt-6 border-t border-gray-200">
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <p className="text-gray-500">Model Type</p>
            <p className="font-semibold text-gray-800 capitalize">
              {prediction.model_type.replace('_', ' ')}
            </p>
          </div>
          <div>
            <p className="text-gray-500">Analysis Time</p>
            <p className="font-semibold text-gray-800">
              {new Date(prediction.timestamp).toLocaleTimeString()}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default PredictionResults;
