"""GPU split scoring for the pinned MA-GBT implementation, with tree-prefix checks."""

import argparse
from contextlib import contextmanager
from copy import copy
import time
import weakref

import cupy as cp
import joblib
import numpy as np
import pandas as pd
from malearn.estimators.classification import MAGBTClassifier
from malearn.estimators.regression import MADTRegressor
from malearn.estimators.tree import ExtendedTree

from matched_boosting_gpu import (
    LEARNING_RATE, MA_ALPHAS, ML, ROOT, ROUNDS, SEEDS, ab_data, augment, encode,
    load_cases, protocol, read, relative, score_metrics, sha, verify_freezes, write,
)


SOURCE = r"""
extern "C" __global__ void split_scores(
    const float* x, const double* y, const double* w,
    const double* totals, const double* totals2, const double total_weight,
    const int n, const int features, double* scores, int* indices
) {
    const int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= features) return;
    double best = -1.0 / 0.0;
    int chosen = -1;
    double low = 0.0, low2 = 0.0, nlow = 0.0;
    double high = totals[f], high2 = totals2[f], nhigh = total_weight;
    if (x[f] != x[(n-1)*features + f]) {
        for (int i = 0; i < n - 1; ++i) {
            const int index = i * features + f;
            const double yi = y[index], wi = w[index], square = (yi * yi) * wi;
            nlow += wi;
            low += yi * wi;
            low2 += square;
            nhigh -= wi;
            high -= yi * wi;
            high2 -= square;
            if (nlow == 0.0) continue;
            if (nhigh == 0.0) break;
            const double a = x[index], b = x[index + features];
            const double abs_b = b < 0.0 ? -b : b;
            const double diff = a > b ? a - b : b - a;
            if (diff <= 1e-8 + 1e-5 * abs_b) continue;
            const double vl = low2/nlow - (low*low)/(nlow*nlow);
            const double vh = high2/nhigh - (high*high)/(nhigh*nhigh);
            const double score = -(nhigh*vh + nlow*vl);
            if (score > best) { best = score; chosen = i; }
        }
    }
    scores[f] = best;
    indices[f] = chosen;
}

extern "C" __global__ void apply_tree(
    const float* x, const long long* left, const long long* right,
    const long long* feature, const double* threshold,
    const int n, const int features, long long* output
) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int node = 0;
    while (left[node] != -1) {
        node = x[i * features + feature[node]] <= threshold[node] ? left[node] : right[node];
    }
    output[i] = node;
}
"""


@contextmanager
def cuda_trees():
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("No CUDA device for MA-GBT")
    split_scores = cp.RawKernel(SOURCE, "split_scores", options=("--fmad=false",))
    apply_tree = cp.RawKernel(SOURCE, "apply_tree", options=("--fmad=false",))
    split_scores.compile()
    apply_tree.compile()
    previous_candidates = MADTRegressor._get_split_candidates
    had_override = "_get_split_candidates" in MADTRegressor.__dict__
    previous_apply = ExtendedTree.apply
    roots = {}
    matrices = {}
    launches = {"splits": 0, "routes": 0}

    def candidates(self, x, y, missing, weight, depth, random_state):
        features = np.arange(self.n_features_in_)
        random_state.shuffle(features)
        n, width = x.shape
        key = id(x)
        entry = roots.get(key)
        if entry is None or entry[0]() is not x or not np.array_equal(entry[1], weight):
            order = np.argsort(x.T, axis=1)
            xs = np.take_along_axis(x.T, order, axis=1)
            ws = np.ascontiguousarray(weight[order], dtype=np.float64)
            gpu_x = cp.asarray(np.ascontiguousarray(xs.T, dtype=np.float32))
            gpu_w = cp.asarray(np.ascontiguousarray(ws.T))
            entry = (weakref.ref(x), weight.copy(), order, xs, ws, gpu_x, gpu_w)
            if depth == 0:
                roots.clear()
                roots[key] = entry
        _, _, order, xs, ws, gpu_x, gpu_w = entry
        ys = np.ascontiguousarray(y[order], dtype=np.float64)
        totals = cp.asarray(np.sum(ys * ws, axis=1))
        totals2 = cp.asarray(np.sum(ys ** 2 * ws, axis=1))
        values, indices = cp.empty(width, np.float64), cp.empty(width, np.int32)
        split_scores(((width + 63) // 64,), (64,), (
            gpu_x, cp.asarray(np.ascontiguousarray(ys.T)), gpu_w, totals, totals2,
            np.float64(np.sum(weight)), np.int32(n), np.int32(width), values, indices,
        ))
        launches["splits"] += 1
        scores, selected = values.get(), indices.get()
        if missing is not None:
            scores -= self.alpha * np.mean(weight[:, None] * missing, axis=0)
        for feature in features:
            i = selected[feature]
            if i < 0:
                yield -np.inf, None, None
            else:
                yield scores[feature], feature, .5 * (xs[feature, i] + xs[feature, i + 1])

    def apply(self, x):
        n, width = x.shape
        key = id(x)
        entry = matrices.get(key)
        if entry is None or entry[0]() is not x:
            matrices.clear()
            entry = (weakref.ref(x), cp.asarray(np.ascontiguousarray(x, dtype=np.float32)))
            matrices[key] = entry
        out = cp.empty(n, np.int64)
        arguments = tuple(cp.asarray(values, dtype=np.int64) for values in
                          (self.children_left, self.children_right, self.feature))
        apply_tree(((n + 127) // 128,), (128,), (
            entry[1], *arguments, cp.asarray(self.threshold, dtype=np.float64),
            np.int32(n), np.int32(width), out,
        ))
        launches["routes"] += 1
        return out.get()

    MADTRegressor._get_split_candidates = candidates
    ExtendedTree.apply = apply
    try:
        yield launches
    finally:
        ExtendedTree.apply = previous_apply
        if had_override:
            MADTRegressor._get_split_candidates = previous_candidates
        else:
            del MADTRegressor._get_split_candidates


def label(augmented, alpha):
    penalty = "off" if alpha is None else ("weak" if alpha == .001 else "strong")
    return f"ma_{'gcs60' if augmented else 'plain'}_{penalty}"


def train(augmented, alpha, seed, trees):
    raw, _, y, _, schemas = ab_data()
    frame, labels, weights = augment(raw, y, "final", augmented)
    matrix, missing = encode(frame, schemas["Full"]["final"])
    model = MAGBTClassifier(
        n_estimators=trees, max_depth=3, learning_rate=LEARNING_RATE, loss="log_loss",
        subsample=1., random_state=seed, alpha=1. if alpha is None else alpha,
    )
    start = time.monotonic()
    with cuda_trees() as launches:
        model.fit(matrix, labels, M=None if alpha is None else missing, sample_weight=weights)
    if not all(launches.values()) or len(model.estimators_) != trees:
        raise RuntimeError(f"GPU fit did not satisfy tree budget: {launches}")
    return model, dict(launches), time.monotonic() - start


def gpu_check(digest):
    previous = read(ML / "artifacts/p63_report_five_seed/ma_frozen.json")["records"]
    records = []
    for augmented, alpha in ((False, None), (True, None), (True, .001), (True, 1000.)):
        saved = next(r for r in previous if r["seed"] == 42 and r["alpha"] == alpha and r["augmentation"] == augmented)
        if sha(ML / saved["file"]) != saved["model_sha256"]:
            raise ValueError("Reference MA-GBT checkpoint changed")
        reference = joblib.load(ML / saved["file"])
        model, launches, elapsed = train(augmented, alpha, 42, 3)
        for expected, tree in zip(reference.estimators_[:3].ravel(), model.estimators_.ravel(), strict=True):
            for attr in ("children_left", "children_right", "feature", "threshold"):
                np.testing.assert_array_equal(getattr(expected.tree_, attr), getattr(tree.tree_, attr))
            np.testing.assert_allclose(tree.tree_.value, expected.tree_.value, rtol=1e-10, atol=1e-10)
        tag = label(augmented, alpha)
        records.append(dict(component=tag, seconds=elapsed, launches=launches, matched_tree_prefix=True))
        print("CUDA CHECK", tag, round(elapsed, 2), flush=True)
    write(ROOT / "ma_cuda_check.json", dict(protocol_sha256=digest, source_sha256=sha(__file__), cases=records))


def prefix(model, trees):
    result = copy(model)
    result.estimators_ = model.estimators_[:trees].copy()
    result.n_estimators = result.n_estimators_ = trees
    result.train_score_ = model.train_score_[:trees].copy()
    return result


def fit_all(digest):
    check = read(ROOT / "ma_cuda_check.json")
    if check["protocol_sha256"] != digest or check["source_sha256"] != sha(__file__):
        raise ValueError("MA-GBT CUDA equivalence must pass for this source")
    records = []
    for augmented in (False, True):
        for alpha in MA_ALPHAS:
            for seed in SEEDS:
                tag = label(augmented, alpha)
                receipt = ROOT / "ma_jobs" / f"{tag}_s{seed}.json"
                if receipt.exists():
                    saved = read(receipt)
                    for row in saved:
                        if row["protocol_sha256"] != digest or row["source_sha256"] != sha(__file__) or sha(ML / row["file"]) != row["sha256"]:
                            raise ValueError(f"Invalid saved MA-GBT fit: {receipt}")
                else:
                    print("CUDA MA FIT", tag, seed, flush=True)
                    model, launches, elapsed = train(augmented, alpha, seed, ROUNDS[-1])
                    saved = []
                    for trees in ROUNDS:
                        checkpoint = prefix(model, trees)
                        path = ROOT / "models" / f"{tag}_{trees}_d3_s{seed}.joblib"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temp = path.with_suffix(".tmp")
                        joblib.dump(checkpoint, temp)
                        temp.replace(path)
                        saved.append(dict(
                            algorithm="ma_gbt", component=tag, trees=trees, depth=3, seed=seed, alpha=alpha,
                            file=relative(path), sha256=sha(path), protocol_sha256=digest, source_sha256=sha(__file__),
                            seconds=elapsed, launches=launches, device="cuda", trained_rounds=ROUNDS[-1],
                        ))
                    write(receipt, saved)
                    print("CUDA MA DONE", tag, seed, round(elapsed, 1), flush=True)
                records.extend(saved)
    write(ROOT / "ma_frozen.json", dict(protocol_sha256=digest, selection_data="A/B only", models=records))


def evaluate(digest):
    from ma_matched_runtime import reliance

    verify_freezes(digest)
    schema = ab_data()[-1]["Full"]["final"]
    records = read(ROOT / "ma_frozen.json")["models"]
    results = []
    with cuda_trees():
        for case, raw, _, y in load_cases():
            x, missing = encode(raw, schema)
            for row in records:
                model = joblib.load(ML / row["file"])
                scores = model.predict_proba(x)[:, 1]
                results.append({k: row[k] for k in ("algorithm", "component", "trees", "depth", "seed", "alpha")} |
                               dict(cohort=case, rho=reliance(model, x, missing), **score_metrics(y, scores)))
            print("EVALUATED MA", case, len(records), flush=True)
    pd.DataFrame(results).to_csv(ROOT / "ma_per_seed.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "fit", "evaluate"))
    args = parser.parse_args()
    {"check": gpu_check, "fit": fit_all, "evaluate": evaluate}[args.stage](protocol())
