import React from 'react';

function ModelSelector({ selectedModel, onModelChange }) {
  const models = [
    {
      id: 'general',
      name: 'General Detection',
      description: 'General purpose disease detection',
      icon: '🔍'
    },
    {
      id: 'chest_xray',
      name: 'Chest X-Ray',
      description: 'Pneumonia, COVID-19, TB detection',
      icon: '🫁'
    },
    {
      id: 'retinopathy',
      name: 'Diabetic Retinopathy',
      description: 'Retinal disease detection',
      icon: '👁️'
    },
    {
      id: 'skin_cancer',
      name: 'Skin Cancer',
      description: 'Melanoma and skin lesion analysis',
      icon: '🔬'
    }
  ];

  return (
    <div className="bg-white rounded-2xl shadow-lg p-6">
      <h2 className="text-xl font-bold text-gray-800 mb-4">Select Detection Model</h2>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {models.map((model) => (
          <button
            key={model.id}
            onClick={() => onModelChange(model.id)}
            className={`p-4 rounded-xl border-2 transition-all duration-200 text-left ${
              selectedModel === model.id
                ? 'border-blue-500 bg-blue-50 shadow-md'
                : 'border-gray-200 hover:border-blue-300 hover:shadow-sm'
            }`}
          >
            <div className="text-3xl mb-2">{model.icon}</div>
            <h3 className="font-semibold text-gray-800 mb-1">{model.name}</h3>
            <p className="text-xs text-gray-600">{model.description}</p>
          </button>
        ))}
      </div>
    </div>
  );
}

export default ModelSelector;
