# Conformal Coverage Lab

Original, standard-library-only CPU research workbench: how do fixed-width and locally scaled residual split-conformal intervals trade coverage against width under heteroscedasticity and test shift?

Python 3.10+, Node 18+ for browser tests. No install, paid API, GPU or downloaded dataset.

```sh
python -W error conformal_lab.py test
python -W error -m unittest test_export
python -W error export_workbench.py check
node test_browser.cjs
python conformal_lab.py demo --x 0.75 --seed 131 --variant local
python -m http.server 8000 --directory docs
```

Open the [public workbench](https://blank-2340.github.io/conformal-coverage-lab/) or http://localhost:8000 for browser CPU interval inference from saved fitted weights/scales/calibration scores. Select seed, variant, alpha, test overlay and type x; press Enter. **No browser fitting or new trials.** Editing x clears the previous plot/detail until evaluation, and failed evaluations clear stale outputs; the saved aggregate table remains unchanged. The coverage table and test points are saved Python results at alpha=.1, not recomputed for other live alpha choices. The 1% choice correctly produces infinite endpoints with only 64 calibration points. The public URL and core controls were verified December 1, meeting bounded educational showcase acceptance; mobile and full screen-reader audits remain pending.

The example predicts 1.0228713948345534 at x=.75, with interval [0.2112969252053435, 1.8344458644637633]. This is not a per-x guarantee.

## Architecture and fixed protocol

`conformal_lab.py`: explicit 3x3 polynomial ridge solve, weights regularized at .01 but not bias; four fixed x-bin training-residual RMS scales with .05 floor/global empty-bin fallback. Separate calibration uses absolute or scaled absolute residuals, rank ceil((n+1)(1-alpha)), and infinity if rank exceeds calibration size. Closed intervals include ties. Immutable identities reject split overlap. No test tuning or downstream refitting.

Seeds 131/271/409, each 128 train /64 calibration /512 test. Original mean .5+1.2x-.6x², sigma=.08+.175(x+1), uniform x and Gaussian noise. Test feature shift maps x to [0,1]; noise shift multiplies noise by 1.8. Conditions reuse base draws and IDs: 1536 unique heldout bases, 4608 condition points, 9216 interval observations, not independent examples. Groups x<0/x>=0 are descriptive only.

`export_workbench.py` binds core/exporter/browser-engine SHA256, saved full study, three fitted mean/scale models with two calibration score arrays each, test points and 1458 Python reference interval probes. `docs/engine.js` does live inference/quantile selection only. The browser requires each planned seed and each of its 486 distinct probes, checks finite values without type coercion, and requires both explicit `null` bounds for unbounded intervals. Missing or mismatched probes stop live inference before the evaluate button is enabled. Hashes establish consistency, not authenticity or hardware attestation. No third-party code, assets, private data or paper text incorporated.

Regenerate the task-owned artifact with `python export_workbench.py export`; `check` fully recomputes all models/study/points/probes, not just hashes. Browser overlays use a fixed y-range [-3,3]; omitted off-plot points still count in saved metrics. Bin discontinuities are preserved. Infinity has no finite band. Node tests exercise a simulated DOM/canvas, not a real browser or screen reader.

## Actual CPU results

Three-seed means, fixed alpha=.1. Width in original target units. No significance claim.

| Test | Constant coverage | Local coverage | Constant width | Local width |
|---|---:|---:|---:|---:|
| IID | 95.18% | 94.99% | 1.0473 | 1.0094 |
| Feature shift | 88.22% | 95.31% | 1.0473 | 1.3267 |
| Noise ×1.8 | 76.17% | 74.67% | 1.0473 | 1.0094 |

No universal winner: local intervals are wider under feature shift and have worse coverage under noise shift. Both fall below 90% under noise shift. Full counts, group diagnostics and coverage sample SD are in `docs/evidence.json`. This is a tiny designed synthetic diagnostic, not population-level or real-data evidence.

## Limitations and attribution

Split conformal's guarantee is marginal under exchangeability, not for every x/group, every finite test set, fixed realized calibration set or shifted distribution. Training-residual local scales can overfit. This is polynomial regression with local residual scaling, **not quantile regression or a faithful CQR reproduction**. No novelty, state-of-the-art, hiring or GPU claim.

Mathematical background: [Romano, Patterson, Candes (2019), Sections 3/5](https://proceedings.neurips.cc/paper/2019/file/5103c3584b063c431bd1268e9b5e76fb-Paper.pdf); distribution/exchangeability limits: [Barber et al. (2023)](https://arxiv.org/abs/2202.13415). Original code/data under MIT, see LICENSE.
