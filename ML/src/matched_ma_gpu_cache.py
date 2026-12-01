"""Fit MA-GBT seeds independently while caching identical CUDA split calculations."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256

import numpy as np
from malearn.estimators.regression import MADTRegressor

import matched_ma_cuda as ma
from matched_ma_cuda_pool import fit


def signature(x, y, missing, weight):
    digest = sha256()
    for group in (x, y, missing, weight):
        if group is None:
            digest.update(b"no-mask")
            continue
        data = np.ascontiguousarray(group)
        digest.update(str((data.shape, data.dtype)).encode())
        digest.update(memoryview(data).cast("B"))
    return digest.digest()


def fit_seeds(parameters):
    augmented, alpha, digest = parameters
    cache = {}
    source_context = ma.cuda_trees
    statistics = {"hit": 0, "miss": 0}

    @contextmanager
    def reuse_cuda():
        with source_context() as counters:
            gpu = MADTRegressor._get_split_candidates
            first_node = True

            def candidates(model, x, y, missing, weight, depth, rng):
                nonlocal first_node
                key = signature(x, y, missing, weight)
                if not first_node and key in cache:
                    # Feature shuffling is the author's only RNG use at this node.
                    # The original tuple max is invariant to order, including exact ties.
                    features = np.arange(model.n_features_in_)
                    rng.shuffle(features)
                    statistics["hit"] += 1
                    yield from cache[key]
                    return
                first_node = False
                result = tuple(gpu(model, x, y, missing, weight, depth, rng))
                cache[key] = result
                statistics["miss"] += 1
                yield from result

            MADTRegressor._get_split_candidates = candidates
            try:
                yield counters
            finally:
                MADTRegressor._get_split_candidates = gpu

    ma.cuda_trees = reuse_cuda
    try:
        for seed in ma.SEEDS:
            fit((augmented, alpha, seed, digest))
    finally:
        ma.cuda_trees = source_context
    tag = ma.label(augmented, alpha)
    artifact = ma.ROOT / f"{tag}_cuda_cache.json"
    if statistics["miss"] or not artifact.exists():
        ma.write(artifact, dict(protocol_sha256=digest,
                               cache_source_sha256=ma.sha(__file__), **statistics))
        print("CUDA MA CACHE", tag, statistics, flush=True)


if __name__ == "__main__":
    digest = ma.protocol()
    check = ma.read(ma.ROOT / "ma_cuda_check.json")
    if check["protocol_sha256"] != digest or check["source_sha256"] != ma.sha(ma.__file__):
        raise ValueError("MA-GBT CUDA equivalence must pass")
    # The original runner still owns plain/off. Work independently on the fixed penalty arms.
    with ProcessPoolExecutor(max_workers=2) as executor:
        list(executor.map(fit_seeds, [(False, .001, digest), (False, 1000., digest)]))
