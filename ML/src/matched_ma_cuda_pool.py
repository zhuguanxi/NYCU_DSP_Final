"""Schedule disjoint MA-GBT jobs on one CUDA device, with exact GPU mask routing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import weakref

import cupy as cp
import joblib
import numpy as np
from malearn.estimators.base import BaseMADT

import matched_ma_cuda as ma


RELIANCE = r"""
extern "C" __global__ void visited_mask(
    const float* x, const signed char* missing, const unsigned char* keep,
    const long long* left, const long long* right, const long long* features,
    const double* threshold, const int n, const int width, const int max_depth,
    signed char* output
) {
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= n || !keep[row]) return;
    int node = 0;
    for (int depth = 0; left[node] != -1 && depth <= max_depth; ++depth) {
        const int index = row * width + features[node];
        output[index] = missing[index];
        node = x[index] <= threshold[node] ? left[node] : right[node];
    }
}
"""


@contextmanager
def gpu_reliance():
    kernel = cp.RawKernel(RELIANCE, "visited_mask")
    original = BaseMADT.compute_missingness_reliance
    inputs = {}

    def reliance(self, x, missing, sample_mask=None, reduce=True, max_depth=None):
        n, width = x.shape
        entry = inputs.get(id(x))
        if entry is None or entry[0]() is not x:
            inputs.clear()
            entry = (weakref.ref(x), cp.asarray(np.ascontiguousarray(x, dtype=np.float32)))
            inputs[id(x)] = entry
        keep = np.ones(n, np.uint8) if sample_mask is None else np.asarray(sample_mask, dtype=np.uint8)
        tree = self.tree_
        mask = cp.zeros((n, width), dtype=np.int8)
        route = [cp.asarray(v, dtype=np.int64) for v in (tree.children_left, tree.children_right, tree.feature)]
        kernel(((n + 127) // 128,), (128,), (
            entry[1], cp.asarray(np.ascontiguousarray(missing, dtype=np.int8)), cp.asarray(keep),
            *route, cp.asarray(tree.threshold, dtype=np.float64), np.int32(n), np.int32(width),
            np.int32(self.max_depth if max_depth is None else max_depth), mask,
        ))
        if reduce:
            return float(mask.max(axis=1).mean().get())
        return mask.get().astype(missing.dtype, copy=False)

    BaseMADT.compute_missingness_reliance = reliance
    try:
        yield
    finally:
        BaseMADT.compute_missingness_reliance = original


def compare_prefix():
    previous = ma.read(ma.ML / "artifacts/p63_report_five_seed/ma_frozen.json")["records"]
    for alpha in (.001, 1000.):
        record = next(r for r in previous if r["seed"] == 42 and r["alpha"] == alpha and r["augmentation"])
        if ma.sha(ma.ML / record["file"]) != record["model_sha256"]:
            raise ValueError("Existing MA-GBT reference changed")
        reference = joblib.load(ma.ML / record["file"])
        with gpu_reliance():
            result, _, elapsed = ma.train(True, alpha, 42, 3)
        for expected, actual in zip(reference.estimators_[:3].ravel(), result.estimators_.ravel(), strict=True):
            for name in ("children_left", "children_right", "feature", "threshold"):
                np.testing.assert_array_equal(getattr(expected.tree_, name), getattr(actual.tree_, name))
            np.testing.assert_allclose(expected.tree_.value, actual.tree_.value, atol=1e-10, rtol=1e-10)
        print("CUDA RELIANCE CHECK", alpha, round(elapsed, 2), flush=True)


def fit(job):
    augmented, alpha, seed, digest = job
    tag = ma.label(augmented, alpha)
    receipt = ma.ROOT / "ma_jobs" / f"{tag}_s{seed}.json"
    if receipt.exists():
        saved = ma.read(receipt)
        for row in saved:
            if row["protocol_sha256"] != digest or ma.sha(ma.ML / row["file"]) != row["sha256"]:
                raise ValueError(f"Existing MA-GBT receipt changed: {receipt}")
        return tag, seed
    print("CUDA MA FIT", tag, seed, flush=True)
    with gpu_reliance():
        model, launches, elapsed = ma.train(augmented, alpha, seed, ma.ROUNDS[-1])
    outputs = []
    for trees in ma.ROUNDS:
        checkpoint = ma.prefix(model, trees)
        path = ma.ROOT / "models" / f"{tag}_{trees}_d3_s{seed}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        joblib.dump(checkpoint, temp)
        temp.replace(path)
        outputs.append(dict(
            algorithm="ma_gbt", component=tag, trees=trees, depth=3, seed=seed, alpha=alpha,
            file=ma.relative(path), sha256=ma.sha(path), protocol_sha256=digest,
            source_sha256=ma.sha(ma.__file__), gpu_mask_source_sha256=ma.sha(__file__),
            seconds=elapsed, launches=launches, device="cuda", trained_rounds=ma.ROUNDS[-1],
        ))
    ma.write(receipt, outputs)
    print("CUDA MA DONE", tag, seed, round(elapsed, 1), flush=True)
    return tag, seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    digest = ma.protocol()
    check = ma.read(ma.ROOT / "ma_cuda_check.json")
    if check["protocol_sha256"] != digest or check["source_sha256"] != ma.sha(ma.__file__):
        raise ValueError("MA-GBT CUDA split verification changed")
    compare_prefix()
    # The active original runner owns the plain jobs. Start only the augmented jobs here.
    jobs = [(True, alpha, seed, digest) for alpha in ma.MA_ALPHAS for seed in ma.SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(fit, jobs))
