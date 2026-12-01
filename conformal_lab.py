"""Conformal Coverage Lab: original bounded CPU regression workbench.

Question: how do constant-width and locally scaled split-conformal intervals
trade coverage and width under heteroscedasticity and controlled test shift?
Python 3.10+, standard library only. Commands:
  python -W error conformal_lab.py test
  python conformal_lab.py study
  python conformal_lab.py demo --x 0.75 --seed 131 --variant local

Architecture: explicit 3x3 polynomial ridge solve (bias unregularized), four
fixed-bin training-residual RMS scales with .05 floor/global empty-bin fallback,
then independent calibration of absolute or scaled absolute residuals. No
autodiff/framework, quantile regression or faithful CQR reproduction claim.
Rank is ceil((n_cal+1)*(1-alpha)), using decimal-string rational alpha to avoid
integer-boundary float mistakes; rank > n_cal means infinity, never clamping.
Intervals are closed; ties count as covered. The interval API returns infinite
endpoints when necessary; JSON metric summaries use null mean_width plus an
unbounded flag. The fixed CLI study/demo use finite calibrated quantiles.

Frozen study BEFORE execution: seeds131/271/409; 128 training,64 calibration,
512 test points/seed; alpha .1; ridge .01; four bins; no output/test tuning.
Original y=.5+1.2*x-.6*x*x+sigma(x)*epsilon, sigma=.08+.175*(x+1),
x uniform[-1,1], epsilon standard Gaussian, independent train/calibration/test
PRNG streams and IDs. Test conditions: iid, feature shift x=(u+1)/2, and
noise multiplier1.8. Conditions share base u/epsilon and IDs, not independent
replicates. Both methods share fits/splits/test cases. Groups x<0 / x>=0 are
descriptive, NOT conditional coverage guarantees. Report per-seed counts/widths,
mean/sampleSD across three seeds, not significance or a population estimate.

Split conformal has a marginal exchangeability-based guarantee, not 90% for
each finite test set, every x/group, a fixed realized calibration set or shifted
distribution. Locally fitted scale can be poor, especially from in-sample
residuals; no universal gain, novelty, SOTA, real-data or GPU claim.

Primary attribution (mathematics, no third-party code/data/assets copied):
Romano/Patterson/Candes2019, Sections3/5 (standard/local split conformal):
https://proceedings.neurips.cc/paper/2019/file/5103c3584b063c431bd1268e9b5e76fb-Paper.pdf
Barber/Candes/Ramdas/Tibshirani2023 (exchangeability/drift limitations):
https://arxiv.org/abs/2202.13415

Task continuity, December1,2026: repository created PUBLIC via approved browser
after BLANK-2340 owner/exact-name availability/public checks, initially empty:
https://github.com/BLANK-2340/conformal-coverage-lab . Exactly ONE December repo,
not another November project. First milestone: tested CPU foundation; next add
source-bound saved study, README/architecture/results/license/CI and a useful
public interactive CPU demo, verify actual URL/controls before acceptance.
Monthly deadline December31. Not yet showcase-ready; no hosted demo/CI claimed.
November remains4/5 bounded complete,3/3 showcases, fifth softmax CUDA compile,
device correctness/sanitizers/benchmarks PENDING (no nvcc/nvidia-smi here).
This project does NOT replace that gate; Dec1 inclusive November deadline at risk.
No private Papers content or old project code/data incorporated. Resource-free,
single-automation endAugust31,2027; at most one publication this invocation.

MIT License. Copyright (c) 2026 BLANK-2340
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to
do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import unittest

SEEDS = (131, 271, 409)
CONDITIONS = ("iid", "feature_shift", "noise_shift")
VARIANTS = ("constant", "local")
RIDGE, FLOOR, ALPHA = .01, .05, .1


def finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def coordinate(x):
    if not finite(x) or not -1 <= x <= 1:
        raise ValueError("x must be a finite number in [-1,1]")
    return x


def bin_index(x):
    return min(3, int((coordinate(x)+1)*2))


@dataclass(frozen=True)
class Point:
    identity: int
    x: float
    y: float


def points(rows):
    if not isinstance(rows, (tuple, list)) or not 1 <= len(rows) <= 4096:
        raise ValueError("1..4096 points required")
    for p in rows:
        if not isinstance(p, Point) or type(p.identity) is not int or p.identity < 0:
            raise ValueError("nonnegative integer point identities required")
        coordinate(p.x)
        if not finite(p.y) or abs(p.y) > 100:
            raise ValueError("finite bounded targets required")
    if len({p.identity for p in rows}) != len(rows):
        raise ValueError("duplicate identities")
    return tuple(rows)


@dataclass(frozen=True)
class Model:
    weights: tuple[float, ...]
    scales: tuple[float, ...]
    train_ids: tuple[int, ...]

    def __post_init__(self):
        if (type(self.weights) is not tuple or len(self.weights) != 3 or
                not all(finite(w) and abs(w) <= 1e6 for w in self.weights) or
                type(self.scales) is not tuple or len(self.scales) != 4 or
                not all(finite(s) and FLOOR <= s <= 1e6 for s in self.scales) or
                type(self.train_ids) is not tuple or
                not all(type(i) is int and i >= 0 for i in self.train_ids) or
                len(set(self.train_ids)) != len(self.train_ids)):
            raise ValueError("invalid bounded model")

    def predict(self, x):
        coordinate(x)
        a, b, c = self.weights
        return a+b*x+c*x*x

    def scale(self, x):
        return self.scales[bin_index(x)]


def fit(train):
    train = points(train)
    if len(train) < 3:
        raise ValueError("at least three training points required")
    features = [(1., p.x, p.x*p.x) for p in train]
    n = len(train)
    matrix = [[sum(f[i]*f[j] for f in features)/n +
               (RIDGE if i == j and i > 0 else 0) for j in range(3)] +
              [sum(f[i]*p.y for f, p in zip(features, train))/n]
              for i in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(matrix[r][col]))
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        if abs(matrix[col][col]) < 1e-12:
            raise ValueError("ill-conditioned regression")
        divisor = matrix[col][col]
        matrix[col] = [v/divisor for v in matrix[col]]
        for row in range(3):
            if row != col:
                factor = matrix[row][col]
                matrix[row] = [a-factor*b for a, b in zip(matrix[row], matrix[col])]
    weights = tuple(matrix[i][3] for i in range(3))
    residuals = [(p.y-sum(w*f for w, f in zip(weights, feature)))**2
                 for p, feature in zip(train, features)]
    global_rms = math.sqrt(sum(residuals)/n)
    scales = []
    for group in range(4):
        selected = [r for p, r in zip(train, residuals) if bin_index(p.x) == group]
        scales.append(max(FLOOR, math.sqrt(sum(selected)/len(selected))
                          if selected else global_rms))
    return Model(weights, tuple(scales), tuple(p.identity for p in train))


def conformal_quantile(scores, alpha):
    if not isinstance(scores, (tuple, list)) or not 1 <= len(scores) <= 4096:
        raise ValueError("1..4096 calibration scores required")
    if not all(finite(s) and s >= 0 for s in scores):
        raise ValueError("finite nonnegative scores required")
    if not finite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    rank = math.ceil((len(scores)+1)*(1-Fraction(str(alpha))))
    return (sorted(scores)[rank-1] if rank <= len(scores) else math.inf), rank


@dataclass(frozen=True)
class Calibrated:
    model: Model
    variant: str
    alpha: float
    quantile: float
    rank: int
    calibration_ids: tuple[int, ...]

    def __post_init__(self):
        ids = self.calibration_ids
        if (not isinstance(self.model, Model) or self.variant not in VARIANTS or
                not finite(self.alpha) or not 0 < self.alpha < 1 or
                type(ids) is not tuple or not 1 <= len(ids) <= 4096 or
                not all(type(i) is int and i >= 0 for i in ids) or len(set(ids)) != len(ids) or
                set(ids).intersection(self.model.train_ids)):
            raise ValueError("invalid calibrated model")
        expected_rank = math.ceil((len(ids)+1)*(1-Fraction(str(self.alpha))))
        if (type(self.rank) is not int or self.rank != expected_rank or
                (self.rank > len(ids) and self.quantile != math.inf) or
                (self.rank <= len(ids) and (not finite(self.quantile) or self.quantile < 0))):
            raise ValueError("quantile/rank contract mismatch")

    def interval(self, x):
        center = self.model.predict(x)
        radius = self.quantile*(self.model.scale(x) if self.variant == "local" else 1)
        return center-radius, center+radius


def calibrate(model, calibration, variant="constant", alpha=ALPHA):
    calibration = points(calibration)
    if variant not in VARIANTS:
        raise ValueError("unknown variant")
    ids = tuple(p.identity for p in calibration)
    if set(ids).intersection(model.train_ids):
        raise ValueError("training/calibration identity overlap")
    scores = [abs(p.y-model.predict(p.x))/(model.scale(p.x) if variant == "local" else 1)
              for p in calibration]
    q, rank = conformal_quantile(scores, alpha)
    return Calibrated(model, variant, alpha, q, rank, ids)


def evaluate(calibrated, test):
    test = points(test)
    if {p.identity for p in test}.intersection(
            calibrated.model.train_ids + calibrated.calibration_ids):
        raise ValueError("evaluation identities overlap fitted/calibrated points")
    intervals = [calibrated.interval(p.x) for p in test]
    def summary(indices):
        n = len(indices)
        covered = sum(intervals[i][0] <= test[i].y <= intervals[i][1] for i in indices)
        widths = [intervals[i][1]-intervals[i][0] for i in indices]
        return {"n": n, "covered": covered, "coverage": covered/n if n else None,
                "mean_width": sum(widths)/n if n and all(map(math.isfinite, widths)) else None,
                "unbounded": any(not math.isfinite(w) for w in widths)}
    return {"overall": summary(list(range(len(test)))),
            "groups": [summary([i for i, p in enumerate(test) if (p.x >= 0) == g])
                       for g in (False, True)]}


def mean_function(x):
    return .5+1.2*x-.6*x*x


def dataset(seed, split, condition="iid"):
    if type(seed) is not int or not 0 <= seed <= 100000 or split not in ("train", "calibration", "test"):
        raise ValueError("bounded integer seed and known split required")
    if condition not in CONDITIONS or (split != "test" and condition != "iid"):
        raise ValueError("only test inputs may be shifted")
    index = ("train", "calibration", "test").index(split)+1
    rng = random.Random(seed*1000+index)
    result = []
    for i in range({"train": 128, "calibration": 64, "test": 512}[split]):
        u, epsilon = rng.uniform(-1, 1), rng.gauss(0, 1)
        x = (u+1)/2 if condition == "feature_shift" else u
        multiplier = 1.8 if condition == "noise_shift" else 1
        y = mean_function(x)+(.08+.175*(x+1))*epsilon*multiplier
        result.append(Point(seed*1000000+index*10000+i, x, y))
    return points(result)


def study():
    runs = []
    for seed in SEEDS:
        train, calibration = dataset(seed, "train"), dataset(seed, "calibration")
        model = fit(train)
        for variant in VARIANTS:
            calibrated = calibrate(model, calibration, variant)
            runs.append({"seed": seed, "variant": variant,
                         "train_ids": list(model.train_ids),
                         "calibration_ids": list(calibrated.calibration_ids),
                         "weights": model.weights, "scales": model.scales,
                         "quantile": calibrated.quantile, "rank": calibrated.rank,
                         "conditions": [{"condition": condition,
                             "test_ids": [p.identity for p in dataset(seed, "test", condition)],
                             **evaluate(calibrated, dataset(seed, "test", condition))}
                             for condition in CONDITIONS]})
    aggregate = []
    for condition, variant in itertools.product(CONDITIONS, VARIANTS):
        values = [next(c for c in r["conditions"] if c["condition"] == condition)["overall"]
                  for r in runs if r["variant"] == variant]
        aggregate.append({"condition": condition, "variant": variant,
                          "coverage_mean": statistics.mean(v["coverage"] for v in values),
                          "coverage_sample_sd": statistics.stdev(v["coverage"] for v in values),
                          "width_mean": statistics.mean(v["mean_width"] for v in values)})
    return {"schema": 1, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "protocol": {"seeds": SEEDS, "train": 128, "calibration": 64, "test": 512,
                         "alpha": ALPHA, "ridge": RIDGE, "scale_floor": FLOOR,
                         "groups": ["x<0", "x>=0"], "conditions": CONDITIONS,
                         "pairing": "same test base draws and IDs across conditions/variants",
                         "scope": "original designed synthetic diagnostic; no shift guarantee"},
            "runs": runs, "aggregate": aggregate}


class Tests(unittest.TestCase):
    def test_rank_boundaries_ties_and_infinity(self):
        self.assertEqual(conformal_quantile(list(range(1, 10)), .1), (9, 9))
        self.assertEqual(conformal_quantile([1, 2, 3, 4], .2), (4, 4))
        self.assertEqual(conformal_quantile([3, 3, 1], .5), (3, 2))
        self.assertEqual(conformal_quantile([1], .49), (math.inf, 2))
        self.assertEqual(conformal_quantile([1], .5), (1, 1))
        # Exhaustive discrete ranks computed with integer arithmetic independently.
        for n in range(1, 40):
            for percentage in range(1, 100):
                rank = ((n+1)*(100-percentage)+99)//100
                q, actual = conformal_quantile(list(range(n)), percentage/100)
                self.assertEqual(actual, rank)
                self.assertEqual(q, rank-1 if rank <= n else math.inf)

    def test_invalid_values(self):
        for alpha in (0, 1, -.1, True, math.nan, math.inf, "0.1"):
            with self.assertRaises(ValueError):
                conformal_quantile([1], alpha)
        for scores in ([], [True], [-1], [math.nan], [math.inf], [10**400], ["1"]):
            with self.assertRaises(ValueError):
                conformal_quantile(scores, .1)
        for x in (-1.01, 1.01, math.nan, math.inf, True, "0"):
            with self.assertRaises(ValueError):
                coordinate(x)
        for seed, split, condition in ((True, "test", "iid"), (-1, "test", "iid"),
                                      (1, "unknown", "iid"), (1, "train", "noise_shift")):
            with self.assertRaises(ValueError):
                dataset(seed, split, condition)

    def test_invalid_points_models_and_calibrated_state(self):
        for rows in ([], None, [Point(True, 0, 0)], [Point(-1, 0, 0)],
                     [Point(0, 0, math.nan)], [Point(0, 0, 101)],
                     [Point(0, True, 0)], [(0, 0, 0)]):
            with self.assertRaises(ValueError):
                points(rows)
        model = Model((0., 0., 0.), (1.,)*4, (0,))
        for bad in ({"weights": (0., 0., math.inf)}, {"scales": (.01,)*4},
                    {"train_ids": (0, 0)}, {"train_ids": (True,)},
                    {"weights": (0., 0.)}):
            with self.assertRaises(ValueError):
                replace(model, **bad)
        c = calibrate(model, [Point(1, 0., 1.)], alpha=.5)
        for bad in ({"alpha": True}, {"variant": "unknown"}, {"quantile": math.nan},
                    {"quantile": math.inf}, {"quantile": -1}, {"rank": 2},
                    {"rank": True}, {"calibration_ids": (0,)},
                    {"calibration_ids": (1, 1)}, {"calibration_ids": ()}):
            with self.assertRaises(ValueError):
                replace(c, **bad)
        with self.assertRaises(ValueError):
            calibrate(model, [Point(1, 0., 1.)], "unknown")

    def test_regression_against_exact_fraction_cramers_rule(self):
        xs = [Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(1)]
        ys = [Fraction(2), Fraction(-1), Fraction(3), Fraction(1), Fraction(4)]
        features = [[1, x, x*x] for x in xs]
        matrix = [[sum(f[i]*f[j] for f in features)/5+
                   (Fraction(1, 100) if i == j and i else 0) for j in range(3)] for i in range(3)]
        target = [sum(f[i]*y for f, y in zip(features, ys))/5 for i in range(3)]
        def det(a):
            return sum((1 if (p in ((0, 1, 2), (1, 2, 0), (2, 0, 1))) else -1)*
                       a[0][p[0]]*a[1][p[1]]*a[2][p[2]] for p in itertools.permutations(range(3)))
        model = fit([Point(i, float(x), float(y)) for i, (x, y) in enumerate(zip(xs, ys))])
        for col in range(3):
            replaced = [[target[i] if j == col else matrix[i][j] for j in range(3)] for i in range(3)]
            self.assertAlmostEqual(model.weights[col], float(det(replaced)/det(matrix)), places=12)

    def test_scale_bins_floor_empty_fallback_and_no_mutation(self):
        self.assertEqual([bin_index(x) for x in (-1, -.5, 0, .5, 1)], [0, 1, 2, 3, 3])
        train = (Point(0, -.9, 1), Point(1, -.8, -1), Point(2, -.7, 2))
        original = tuple(train)
        model = fit(train)
        errors = [(p.y-model.predict(p.x))**2 for p in train]
        expected = max(FLOOR, math.sqrt(sum(errors)/3))
        self.assertTrue(all(abs(v-expected) < 1e-12 for v in model.scales))
        self.assertEqual(train, original)
        constant = fit([Point(i, x, 3.) for i, x in enumerate((-1, 0, 1))])
        self.assertTrue(all(abs(w) < 1e-12 for w in constant.weights[1:]))
        self.assertEqual(constant.scales, (FLOOR,)*4)

    def test_known_closed_intervals_counts_and_empty_group(self):
        model = Model((0., 0., 0.), (1., 2., 3., 4.), (0,))
        c = calibrate(model, [Point(1, 0., 1.), Point(2, 0., 2.), Point(3, 0., 3.)], alpha=.5)
        self.assertEqual(c.interval(.5), (-2., 2.))
        result = evaluate(c, [Point(4, -.5, -2), Point(5, .5, 2), Point(6, .5, 3)])
        self.assertEqual(result["overall"], {"n": 3, "covered": 2, "coverage": 2/3,
                                          "mean_width": 4., "unbounded": False})
        local = calibrate(model, [Point(1, -.9, 1), Point(2, -.6, 2), Point(3, -.8, 3)], "local", .5)
        self.assertEqual(local.interval(.7), (-8., 8.))
        empty = evaluate(c, [Point(4, .5, 0)])["groups"][0]
        self.assertEqual(empty, {"n": 0, "covered": 0, "coverage": None,
                                "mean_width": None, "unbounded": False})
        unbounded = calibrate(model, [Point(1, 0., 1.)], alpha=.01)
        summary = evaluate(unbounded, [Point(4, 0., 99.)])["overall"]
        self.assertTrue(summary["unbounded"])
        self.assertIsNone(summary["mean_width"])
        self.assertEqual(summary["coverage"], 1)

    def test_identity_guards_and_protocol_pairing(self):
        seen = set()
        for seed in SEEDS:
            for split, n in (("train", 128), ("calibration", 64), ("test", 512)):
                rows = dataset(seed, split)
                ids = {p.identity for p in rows}
                self.assertEqual(len(rows), n)
                self.assertFalse(ids & seen)
                seen.update(ids)
            for condition in CONDITIONS:
                shifted = dataset(seed, "test", condition)
                iid = dataset(seed, "test")
                self.assertEqual([p.identity for p in shifted], [p.identity for p in iid])
                for p, q in zip(iid, shifted):
                    if condition == "feature_shift":
                        self.assertEqual(q.x, (p.x+1)/2)
                    elif condition == "noise_shift":
                        self.assertEqual(p.x, q.x)
                        self.assertAlmostEqual(q.y-mean_function(q.x), 1.8*(p.y-mean_function(p.x)))
        model = fit(dataset(131, "train"))
        with self.assertRaises(ValueError):
            calibrate(model, dataset(131, "train"))
        c = calibrate(model, dataset(131, "calibration"))
        for invalid in (dataset(131, "train"), dataset(131, "calibration")):
            with self.assertRaises(ValueError):
                evaluate(c, invalid)
        with self.assertRaises(ValueError):
            fit([Point(0, 0., 1.)]*3)

    def test_downstream_label_poisoning_never_refits_upstream(self):
        train, calibration, test = [dataset(131, split) for split in ("train", "calibration", "test")]
        model = fit(train)
        changed_calibration = tuple(replace(p, y=p.y+2) for p in calibration)
        for variant in VARIANTS:
            c = calibrate(model, calibration, variant)
            other = calibrate(model, changed_calibration, variant)
            self.assertEqual(c.model, other.model)
            self.assertNotEqual(c.quantile, other.quantile)
            before = (c, c.interval(.2))
            evaluate(c, tuple(replace(p, y=90.) for p in test))
            self.assertEqual((c, c.interval(.2)), before)
        self.assertEqual(fit(train), model)

    def test_downstream_execution_does_not_call_fit(self):
        from unittest.mock import patch
        model = fit(dataset(271, "train"))
        with patch(__name__+".fit", side_effect=AssertionError("unexpected refit")):
            for variant in VARIANTS:
                c = calibrate(model, dataset(271, "calibration"), variant)
                evaluate(c, dataset(271, "test"))
                c.interval(.75)

    def test_all_study_metrics_against_independent_counts(self):
        report = study()
        self.assertEqual(len(report["runs"]), 6)
        for run in report["runs"]:
            model = fit(dataset(run["seed"], "train"))
            c = calibrate(model, dataset(run["seed"], "calibration"), run["variant"])
            self.assertEqual(run["rank"], 59)
            for condition in run["conditions"]:
                rows = dataset(run["seed"], "test", condition["condition"])
                for group, recorded in [(None, condition["overall"]),
                                         (False, condition["groups"][0]), (True, condition["groups"][1])]:
                    chosen = [p for p in rows if group is None or (p.x >= 0) == group]
                    hits, widths = [], []
                    for p in chosen:
                        scale = model.scales[min(3, int((p.x+1)*2))] if run["variant"] == "local" else 1
                        center = sum(w*x for w, x in zip(model.weights, (1, p.x, p.x*p.x)))
                        hits.append(abs(p.y-center) <= c.quantile*scale)
                        widths.append(2*c.quantile*scale)
                    self.assertEqual(recorded["covered"], sum(hits))
                    self.assertEqual(recorded["n"], len(chosen))
                    if chosen:
                        self.assertAlmostEqual(recorded["coverage"], sum(hits)/len(chosen))
                        self.assertAlmostEqual(recorded["mean_width"], sum(widths)/len(chosen))
        for aggregate in report["aggregate"]:
            selected = [next(c for c in r["conditions"] if c["condition"] == aggregate["condition"])["overall"]
                        for r in report["runs"] if r["variant"] == aggregate["variant"]]
            mean = sum(v["coverage"] for v in selected)/3
            self.assertEqual(mean, aggregate["coverage_mean"])
            self.assertAlmostEqual(math.sqrt(sum((v["coverage"]-mean)**2 for v in selected)/2),
                                   aggregate["coverage_sample_sd"])
            self.assertAlmostEqual(sum(v["mean_width"] for v in selected)/3, aggregate["width_mean"])


def main():
    parser = argparse.ArgumentParser(description="Original bounded split-conformal CPU workbench")
    parser.add_argument("command", choices=("test", "study", "demo"))
    parser.add_argument("--x", type=float, default=.75)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=131)
    parser.add_argument("--variant", choices=VARIANTS, default="local")
    args = parser.parse_args()
    if args.command == "test":
        unittest.main(argv=[__file__], exit=True)
    elif args.command == "study":
        print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
    else:
        model = fit(dataset(args.seed, "train"))
        c = calibrate(model, dataset(args.seed, "calibration"), args.variant)
        low, high = c.interval(args.x)
        print(json.dumps({"x": args.x, "prediction": model.predict(args.x),
                          "interval": [low, high], "rank": c.rank, "quantile": c.quantile,
                          "variant": c.variant, "alpha": c.alpha,
                          "scope": "single fitted synthetic interval, not a per-x coverage guarantee"},
                         allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
