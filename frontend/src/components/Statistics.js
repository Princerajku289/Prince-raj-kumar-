import React, { useMemo } from 'react';

function Statistics({ history }) {
  const stats = useMemo(() => {
    if (!history || history.length === 0) return null;

    const totalPredictions = history.length;
    const avgConfidence = history.reduce((sum, pred) => sum + pred.confidence, 0) / totalPredictions;
    const attentionRequired = history.filter(pred => pred.requires_attention).length;
    
    const classCounts = {};
    history.forEach(pred => {
      classCounts[pred.predicted_class] = (classCounts[pred.predicted_class] || 0) + 1;
    });
    
    const mostCommon = Object.entries(classCounts).sort((a, b) => b[1] - a[1])[0];

    return {
      totalPredictions,
      avgConfidence,
      attentionRequired,
      mostCommon: mostCommon ? mostCommon[0] : 'N/A'
    };
  }, [history]);

  if (!stats) return null;

  return (
    <div className="bg-white rounded-2xl shadow-lg p-6">
      <h2 className="text-xl font-bold text-gray-800 mb-4">Session Statistics</h2>
      
      <div className="grid grid-cols-2 gap-4">
        <div className="p-4 bg-blue-50 rounded-lg">
          <p className="text-sm text-blue-600 font-medium mb-1">Total Scans</p>
          <p className="text-2xl font-bold text-blue-700">{stats.totalPredictions}</p>
        </div>
        
        <div className="p-4 bg-green-50 rounded-lg">
          <p className="text-sm text-green-600 font-medium mb-1">Avg Confidence</p>
          <p className="text-2xl font-bold text-green-700">
            {(stats.avgConfidence * 100).toFixed(0)}%
          </p>
        </div>
        
        <div className="p-4 bg-yellow-50 rounded-lg">
          <p className="text-sm text-yellow-600 font-medium mb-1">Attention Needed</p>
          <p className="text-2xl font-bold text-yellow-700">{stats.attentionRequired}</p>
        </div>
        
        <div className="p-4 bg-purple-50 rounded-lg">
          <p className="text-sm text-purple-600 font-medium mb-1">Most Common</p>
          <p className="text-sm font-bold text-purple-700 truncate" title={stats.mostCommon}>
            {stats.mostCommon}
          </p>
        </div>
      </div>
    </div>
  );
}

export default Statistics;
