'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const {infer}=require('./docs/engine.js');
const bundle=JSON.parse(fs.readFileSync('docs/evidence.json','utf8'));
let count=0;
for(const m of bundle.models)for(const p of m.probes){
  const a=infer(m,p.variant,p.percent,p.x);
  assert.equal(a.rank,p.rank);assert.ok(Math.abs(a.prediction-p.prediction)<1e-12);
  if(p.lower===null){assert.equal(a.lower,-Infinity);assert.equal(a.upper,Infinity);}
  else {assert.ok(Math.abs(a.lower-p.lower)<1e-12);assert.ok(Math.abs(a.upper-p.upper)<1e-12);}
  count++;
}
console.log('PASS Python/JS parity '+count+' interval cases');
const known={weights:[1,2,3],scales:[.1,.2,.3,.4],scores:{local:Array.from({length:64},(_,i)=>i+1),constant:Array(64).fill(2)}};
assert.equal(infer(known,'local',10,0).lower,1-59*.3);
assert.equal(infer(known,'local',10,-.5).lower,.75-59*.2);
assert.equal(infer(known,'constant',20,1).upper,8);
for(const x of [NaN,Infinity,-1.01,1.01,'0',null,true])assert.throws(()=>infer(known,'local',10,x));
for(const p of [0,2,100,'10',NaN])assert.throws(()=>infer(known,'local',p,0));
for(const mutation of [{weights:[NaN,0,0]},{scales:[0,1,1,1]},{scores:{local:[1]}}])assert.throws(()=>infer({...known,...mutation},'local',10,0));
const frozen=JSON.stringify(known);infer(known,'local',10,0);assert.equal(JSON.stringify(known),frozen);
console.log('PASS independent known intervals, bin boundaries, invalid values and no mutation');
async function ui(data){
  const ids=['controls','seed','variant','alpha','x','condition','status','evaluate','summary','detail','field'];
  const elements=Object.fromEntries(ids.map(id=>[id,{value:'',disabled:true,textContent:'',children:[],listeners:{},addEventListener(e,f){this.listeners[e]=f},appendChild(c){this.children.push(c)}}]));
  Object.assign(elements.seed,{value:'131'});elements.variant.value='local';elements.alpha.value='10';elements.x.value='.75';elements.condition.value='iid';
  elements.field.drawn=false;
  const ctx=new Proxy({clearRect(){elements.field.drawn=false},stroke(){elements.field.drawn=true},fill(){elements.field.drawn=true},fillRect(){elements.field.drawn=true}}, {get:(target,key)=>target[key] || (()=>{}),set:(o,k,v)=>(o[k]=v,true)});
  elements.field.getContext=()=>ctx;
  const context={document:{getElementById:id=>elements[id],createElement:()=>({children:[],appendChild(c){this.children.push(c)}})},Conformal:{infer},fetch:async()=>({ok:true,json:async()=>data})};
  vm.runInNewContext(fs.readFileSync('docs/app.js','utf8'),context);
  await new Promise(resolve=>setImmediate(resolve));return elements;
}
(async()=>{
  const e=await ui(bundle);assert.equal(e.evaluate.disabled,false);assert.equal(e.summary.children.length,6);assert.match(e.status.textContent,/1.022871/);
  const submit=()=>e.controls.listeners.submit({preventDefault(){}});
  e.alpha.value='1';submit();assert.match(e.status.textContent,/−∞, \+∞/);assert.match(e.detail.textContent,/SAVED α=10%/);
  e.seed.value='409';e.variant.value='constant';e.alpha.value='20';e.x.value='-1';e.condition.value='noise_shift';submit();assert.match(e.status.textContent,/LIVE CPU/);assert.match(e.detail.textContent,/noise_shift/);
  for(const x of ['', 'NaN','1.1']){e.x.value=x;submit();assert.match(e.status.textContent,/Unavailable/);}
  e.x.value='.2';submit();assert.match(e.status.textContent,/LIVE CPU/);
  console.log('PASS UI default, selectors, saved/live separation, infinity, invalid input and recovery');
  const stale=await ui(bundle), savedRows=stale.summary.children.length;
  assert.equal(stale.field.drawn,true);assert.match(stale.detail.textContent,/seed 131/);
  stale.x.value='';stale.seed.value='409';stale.seed.listeners.change();
  assert.match(stale.status.textContent,/Unavailable/);assert.equal(stale.detail.textContent,'');assert.equal(stale.field.drawn,false);
  stale.x.value='.25';stale.controls.listeners.submit({preventDefault(){}});
  assert.equal(stale.field.drawn,true);assert.match(stale.detail.textContent,/seed 409/);
  stale.x.value='1.1';stale.x.listeners.input();
  assert.equal(stale.field.drawn,false);assert.equal(stale.detail.textContent,'');assert.match(stale.status.textContent,/Evaluate/);
  // Input invalidation runs even when native form validation blocks submit.
  stale.x.value='.5';stale.x.listeners.input();assert.equal(stale.field.drawn,false);
  stale.controls.listeners.submit({preventDefault(){}});assert.equal(stale.field.drawn,true);
  stale.condition.value='unknown';stale.condition.listeners.change();
  assert.match(stale.status.textContent,/Unavailable/);assert.equal(stale.field.drawn,false);assert.equal(stale.detail.textContent,'');
  stale.condition.value='iid';stale.condition.listeners.change();assert.equal(stale.field.drawn,true);
  assert.equal(stale.summary.children.length,savedRows);
  console.log('PASS stale plot/detail clearing on edit and failure, native-validation path and recovery');
  const broken=structuredClone(bundle);broken.models[0].probes[0].prediction+=1;
  const f=await ui(broken);assert.equal(f.evaluate.disabled,true);assert.match(f.status.textContent,/parity failed/);f.controls.listeners.submit({preventDefault(){}});assert.match(f.status.textContent,/not loaded/);
  const corruptions = {
    'empty probes': b => { b.models[0].probes = []; },
    'missing probe': b => { b.models[0].probes.pop(); },
    'duplicate probe': b => { b.models[0].probes[1] = b.models[0].probes[0]; },
    'missing prediction': b => { delete b.models[0].probes[0].prediction; },
    'missing finite bound': b => { delete b.models[0].probes.find(p => p.percent === 10).upper; },
    'coercible finite bound': b => { const p = b.models[0].probes.find(p => p.percent === 10); p.upper = String(p.upper); },
    'missing unbounded sentinel': b => { delete b.models[0].probes[0].upper; },
    'wrong grid coordinate': b => { b.models[0].probes[0].x = -.999; },
    'duplicate seed': b => { b.models[1].seed = b.models[0].seed; },
    'unexpected seed': b => { b.models[1].seed = 999; },
  };
  for (const [name, corrupt] of Object.entries(corruptions)) {
    const altered = structuredClone(bundle); corrupt(altered);
    const rejected = await ui(altered);
    assert.equal(rejected.evaluate.disabled, true, name);
    assert.match(rejected.status.textContent, /Unavailable: Python parity failed/, name);
    assert.equal(rejected.summary.children.length, 0, name);
    assert.equal(rejected.field.drawn, false, name);
  }
  const reordered=structuredClone(bundle);
  reordered.models.reverse();reordered.models.forEach(m=>m.probes.reverse());
  assert.equal((await ui(reordered)).evaluate.disabled,false,'order does not affect complete parity');
  console.log('PASS complete parity grid, strict reference values, and seed coverage');
  const html=fs.readFileSync('docs/index.html','utf8');for(const id of ['seed','variant','alpha','x'])assert.match(html,new RegExp('<label>[^<]*(?:<[^>]*>[^<]*</[^>]*>)*[^]*?id="'+id+'"'));
  assert.match(html,/role="status" aria-live="polite"/);assert.match(html,/type="number" min="-1" max="1"/);
  console.log('PASS parity failure blocks inference; keyboard form and live-region markup');
})().catch(e=>{console.error(e);process.exitCode=1});
