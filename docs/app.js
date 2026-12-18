(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  let data = null;
  const fmt = v => Number.isFinite(v) ? v.toFixed(6) : (v < 0 ? '−∞' : '+∞');
  function verifyParity(models) {
    // Match the fixed exporter grid without trusting array order or merely
    // comparing the entries that happen to be present in the bundle.
    const missingSeeds = new Set([131, 271, 409]);
    const grid = [];
    for (const variant of ['constant', 'local'])
      for (const percent of [1, 10, 20])
        for (let i = 0; i <= 80; i++) grid.push(JSON.stringify([variant, percent, -1+i/40]));
    const near = (a, b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a-b) <= 1e-10;
    for (const model of models) {
      if (!missingSeeds.delete(model?.seed) || !Array.isArray(model.probes) || model.probes.length !== grid.length)
        return false;
      const missing = new Set(grid);
      for (const p of model.probes) {
        if (!p || !missing.delete(JSON.stringify([p.variant, p.percent, p.x]))) return false;
        const actual = Conformal.infer(model, p.variant, p.percent, p.x);
        if (actual.rank !== p.rank || !near(actual.prediction, p.prediction)) return false;
        if (actual.rank > 64) {
          if (p.lower !== null || p.upper !== null || actual.lower !== -Infinity || actual.upper !== Infinity)
            return false;
        } else if (!near(actual.lower, p.lower) || !near(actual.upper, p.upper)) return false;
      }
    }
    return missingSeeds.size === 0;
  }
  function clearResult() {
    byId('detail').textContent = '';
    byId('field').getContext('2d').clearRect(0,0,800,400);
  }
  function render(event) {
    if (event) event.preventDefault();
    try {
      if (!data) throw new Error('Evidence is not loaded');
      if (byId('x').value.trim() === '') throw new Error('Enter x in [-1,1]');
      const model = data.models.find(m => m.seed === Number(byId('seed').value));
      const variant = byId('variant').value, percent = Number(byId('alpha').value);
      const x = Number(byId('x').value), result = Conformal.infer(model, variant, percent, x);
      byId('status').textContent = `LIVE CPU: prediction ${fmt(result.prediction)}, interval [${fmt(result.lower)}, ${fmt(result.upper)}], rank ${result.rank}/64, α=${percent}%. No new labels or fitting.`;
      const condition = byId('condition').value;
      if (!['iid','feature_shift','noise_shift'].includes(condition)) throw new Error('Unknown condition');
      const saved = data.study.runs.find(r => r.seed === model.seed && r.variant === variant).conditions.find(c => c.condition === condition);
      byId('detail').textContent = `SAVED α=10%, seed ${model.seed}, ${variant}, ${condition}: ${saved.overall.covered}/${saved.overall.n} covered. Groups x<0 / x≥0: ` + saved.groups.map(g => g.n ? `${g.covered}/${g.n}` : 'empty').join(' / ') + '. Group diagnostics are not guarantees.';
      const ctx = byId('field').getContext('2d');
      const px = z => (z+1)*400, py = z => 400-(z+3)*400/6;
      ctx.clearRect(0,0,800,400);
      ctx.strokeStyle = '#dce3ea'; ctx.beginPath(); ctx.moveTo(0,py(0));ctx.lineTo(800,py(0));ctx.stroke();
      // Separate bin polygons preserve actual scale discontinuities.
      for (let bin=0;bin<4;bin++) {
        const values=[];
        for(let i=0;i<=40;i++) {
          const z=-1+bin/2+i/80;
          const sampleX=i===40 && bin<3 ? z-1e-12 : z;
          values.push([z,Conformal.infer(model,variant,percent,sampleX)]);
        }
        if(Number.isFinite(values[0][1].lower)) {
          ctx.fillStyle='rgba(30,100,200,.16)';ctx.beginPath();
          values.forEach(([z,v],i)=>ctx[i?'lineTo':'moveTo'](px(z),py(v.upper)));
          values.slice().reverse().forEach(([z,v])=>ctx.lineTo(px(z),py(v.lower)));ctx.closePath();ctx.fill();
        }
      }
      ctx.fillStyle='#344b66';
      model.tests[condition].forEach(([z,y])=>{if(y>=-3&&y<=3)ctx.fillRect(px(z)-1,py(y)-1,2,2);});
      ctx.strokeStyle='#007748';ctx.beginPath();
      for(let i=0;i<=160;i++){const z=-1+i/80,v=Conformal.infer(model,variant,percent,z);ctx[i?'lineTo':'moveTo'](px(z),py(v.prediction));}ctx.stroke();
      ctx.strokeStyle='#c15c00';ctx.beginPath();ctx.moveTo(px(x),0);ctx.lineTo(px(x),400);ctx.stroke();
    } catch (error) {clearResult();byId('status').textContent='Unavailable: '+error.message;}
  }
  byId('x').addEventListener('input',()=>{
    clearResult();
    byId('status').textContent = data ? 'Input changed. Evaluate interval to update the plot and selected result.' : 'Unavailable: Evidence is not loaded';
  });
  byId('controls').addEventListener('submit',render);
  ['seed','variant','alpha','condition'].forEach(id=>byId(id).addEventListener('change',render));
  fetch('evidence.json').then(r=>{if(!r.ok)throw new Error('HTTP '+r.status);return r.json();}).then(bundle=>{
    if(bundle?.schema!==1 || !Array.isArray(bundle.models) || bundle.models.length!==3)throw new Error('Invalid evidence schema');
    if(!verifyParity(bundle.models))throw new Error('Python parity failed: incomplete or invalid reference grid');
    data=bundle;
    const tbody=byId('summary');
    bundle.study.aggregate.forEach(row=>{
      const tr=document.createElement('tr');
      [row.condition,row.variant,(row.coverage_mean*100).toFixed(2)+'%',(row.coverage_sample_sd*100).toFixed(2),row.width_mean.toFixed(4)].forEach(value=>{const td=document.createElement('td');td.textContent=value;tr.appendChild(td);});tbody.appendChild(tr);
    });
    byId('evaluate').disabled=false;render();
  }).catch(error=>{data=null;byId('evaluate').disabled=true;byId('status').textContent='Unavailable: '+error.message;});
})();
