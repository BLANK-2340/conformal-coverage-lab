/* Original inference only. No browser training or new test experiments. */
(function (root) {
  'use strict';
  function infer(model, variant, percent, x) {
    if (!model || !Array.isArray(model.weights) || model.weights.length !== 3 ||
        !model.weights.every(v => Number.isFinite(v) && Math.abs(v) <= 1e6) ||
        !Array.isArray(model.scales) || model.scales.length !== 4 ||
        !model.scales.every(v => Number.isFinite(v) && v >= .05 && v <= 1e6) ||
        !['constant', 'local'].includes(variant) || ![1, 10, 20].includes(percent) ||
        typeof x !== 'number' || !Number.isFinite(x) || x < -1 || x > 1) {
      throw new Error('Invalid model, variant, alpha or coordinate');
    }
    const scores = model.scores && model.scores[variant];
    if (!Array.isArray(scores) || scores.length !== 64 ||
        !scores.every(v => Number.isFinite(v) && v >= 0)) throw new Error('Invalid calibration scores');
    // Integer percent protocol avoids floating rank-boundary errors.
    const rank = Math.floor((65 * (100-percent) + 99) / 100);
    const q = rank > 64 ? Infinity : scores.slice().sort((a,b) => a-b)[rank-1];
    const prediction = model.weights[0]+model.weights[1]*x+model.weights[2]*x*x;
    const scale = variant === 'local' ? model.scales[Math.min(3, Math.floor((x+1)*2))] : 1;
    return {prediction, lower: prediction-q*scale, upper: prediction+q*scale, rank, quantile:q};
  }
  const api = {infer};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.Conformal = api;
})(globalThis);
