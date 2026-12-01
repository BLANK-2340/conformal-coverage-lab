"""Reproducible source-bound browser data; hashes are consistency, not attestation."""
import argparse
import hashlib
import json
from pathlib import Path
import conformal_lab as lab

ROOT = Path(__file__).resolve().parent


def bundle():
    models = []
    for seed in lab.SEEDS:
        model = lab.fit(lab.dataset(seed, "train"))
        calibration = lab.dataset(seed, "calibration")
        scores = {variant: [abs(p.y-model.predict(p.x)) /
                  (model.scale(p.x) if variant == "local" else 1)
                  for p in calibration] for variant in lab.VARIANTS}
        probes = []
        for variant in lab.VARIANTS:
            for percent in (1, 10, 20):
                c = lab.calibrate(model, calibration, variant, percent/100)
                for i in range(81):
                    x = -1+i/40
                    lo, hi = c.interval(x)
                    probes.append(dict(variant=variant, percent=percent, x=x,
                                       prediction=model.predict(x), rank=c.rank,
                                       lower=lo if lab.finite(lo) else None,
                                       upper=hi if lab.finite(hi) else None))
        models.append(dict(seed=seed, weights=model.weights, scales=model.scales,
                           scores=scores, probes=probes,
                           tests={condition: [[p.x, p.y] for p in lab.dataset(seed, "test", condition)]
                                  for condition in lab.CONDITIONS}))
    sources = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
               for name in ("conformal_lab.py", "export_workbench.py", "docs/engine.js")}
    return dict(schema=1, sources=sources, models=models, study=lab.study())


def encoded():
    return json.dumps(bundle(), sort_keys=True, indent=2, allow_nan=False)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "check"))
    args = parser.parse_args()
    target = ROOT/"docs/evidence.json"
    expected = encoded()
    if args.action == "check":
        if target.read_text() != expected:
            raise SystemExit("bundle differs from full source recomputation")
        print("Full source-bound bundle matches")
    else:
        # Intentional regeneration of this task-owned generated artifact only.
        target.write_text(expected)


if __name__ == "__main__":
    main()
