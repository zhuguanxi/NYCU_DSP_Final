"""Fit and compare the report's tree models with a frozen, A/B-only GPU protocol."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from ma_gbt_p12_inputs import SCHEMA_FILE, encode
from prepare import sha
from report_seed_common import CASES, ML, P60, SEEDS, case_paths, read, relative, write
from stress_missingness_c import CHANNELS, score_metrics
from train_missingness_augmentation import AB_FEATURES, AB_FOLDS, AB_LABELS, SEED, ab_inputs, mask_observed

# Some reused preprocessing modules explicitly hide GPUs for their legacy CPU entry points.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


ROOT = ML / "artifacts/matched_boosting_gpu"
TIMING_AB = ML / "artifacts/p22_temporal_ab_pilot/features_AB_temporal.parquet"
ALGORITHMS = ("xgboost", "lightgbm")
ROUNDS = (300, 650)
GRID_ROUNDS = (100, 300, 650, 1000)
DEPTHS = (2, 3, 5, 7)
FOLDS = (0, 1, 2)
LEARNING_RATE = 0.05
NATIVE_CATEGORIES = {"static_Gender": (0, 1), "static_ICUType": (1, 2, 3, 4)}
COMPONENTS = {
    "full": ("Full", "none", 0.9),
    "elastic": ("Elastic", "none", 0.9),
    "full_gcs60": ("Full", "gcs60", 0.9),
    "elastic_gcs60": ("Elastic", "gcs60", 0.9),
    "original": ("original", "none", 0.9),
    "temporal": ("temporal", "none", 0.9),
    "original_blind": ("original", "blind", 0.9),
    "temporal_blind": ("temporal", "blind", 0.9),
    "full_allcols": ("Full", "none", 1.0),
    "full_gcs60_allcols": ("Full", "gcs60", 1.0),
}
MA_ALPHAS = (None, 0.001, 1000.0)
METRICS = ("ap", "auroc", "brier")


def source_files():
    return [
        AB_FEATURES, AB_LABELS, AB_FOLDS, SCHEMA_FILE, TIMING_AB,
        Path(__file__),
        ML / "src/ma_gbt_p12_inputs.py", ML / "src/train_missingness_augmentation.py",
        ML / "src/stress_missingness_c.py", ML / "src/prepare.py",
    ]


def protocol():
    path = ROOT / "protocol.json"
    expected = {
        "training": "P12 A/B only",
        "scope": "report tree models, excluding the 148-feature reproduction",
        "algorithms": ALGORITHMS, "rounds": ROUNDS, "depth": 3, "seeds": SEEDS,
        "capacity_grid": {"rounds": GRID_ROUNDS, "depths": DEPTHS, "inputs": ["original", "temporal"]},
        "learning_rate": LEARNING_RATE, "row_fraction": 1.0,
        "components": COMPONENTS, "ma_alphas": MA_ALPHAS,
        "all_fits_gpu": True, "early_stopping": False,
        "routing": "use the specialist exclusively when GCS count is zero",
        "blend": "equal log odds of temporal routing and GCS-augmented Elastic",
        "selection": "capacity grid: A/B mean AP, then fewer trees and lower depth",
        "evaluation_cases": CASES,
        "target_statistics_used_for_training": False,
        "sources": {relative(p): sha(p) for p in source_files()},
    }
    expected = json.loads(json.dumps(expected))
    if path.exists():
        if read(path) != expected:
            raise ValueError("Frozen run protocol or training inputs changed")
    else:
        write(path, expected)
    return sha(path)


@lru_cache(maxsize=1)
def ab_data():
    raw, y, folds = ab_inputs()
    timing = pd.read_parquet(TIMING_AB)
    if timing.shape != (8000, 140) or not timing.index.equals(raw.index):
        raise ValueError("A/B timing and original features differ")
    saved = read(SCHEMA_FILE)
    return raw, timing, y, folds, saved["schemas"]


def native_inputs(raw):
    parts = [raw.drop(columns=list(NATIVE_CATEGORIES)).to_numpy(dtype=np.float32)]
    for field, levels in NATIVE_CATEGORIES.items():
        x = raw[field].to_numpy(dtype=np.float32)[:, None]
        parts.append(np.where(np.isnan(x), np.nan, x == levels).astype(np.float32))
    return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)


def inputs(raw, timing, layout, schemas, fold="final"):
    if layout in schemas:
        return encode(raw, schemas[layout][str(fold)])[0]
    return native_inputs(raw if layout == "original" else raw.join(timing))


def mask_timing(timing, rows, channels):
    timing = timing.copy()
    for col in timing:
        if col.split("__", 1)[0].removeprefix("temporal_") in channels:
            timing.loc[rows, col] = 0 if col.endswith("__covered_hours") else np.nan
    return timing


def augment(raw, y, fold, enabled):
    if not enabled:
        return raw, y, np.ones(len(y))
    masked, selected, _ = mask_observed(raw, {"GCS": 60}, SEED + (1000 if fold == "final" else 100 * fold))
    weights = np.ones(len(y))
    weights[selected] = .5
    labels = np.concatenate([y, y[selected]])
    weights = np.concatenate([weights, np.full(len(selected), .5)])
    if weights.sum() != len(y) or weights[labels == 1].sum() != y.sum():
        raise ValueError("GCS copies changed total or positive weight")
    return pd.concat([raw, masked.iloc[selected]]), labels, weights


@lru_cache(maxsize=12)
def prepared(component, fold):
    raw, timing, y, folds, schemas = ab_data()
    if fold != "final":
        train = folds != fold
        raw, timing, y = raw.loc[train], timing.loc[train], y[train]
    layout, recipe, _ = COMPONENTS[component]
    raw, y, weights = augment(raw, y, fold, recipe == "gcs60")
    if recipe == "blind":
        raw, _, _ = mask_observed(raw, {"GCS": 100}, SEED)
        if raw["GCS__count"].ne(0).any():
            raise ValueError("Specialist training retained GCS")
        timing = mask_timing(timing, raw.index, {"GCS"})
    return inputs(raw, timing, layout, schemas, fold), y, weights


def make_model(algorithm, trees, depth, seed, fraction):
    common = dict(n_estimators=trees, max_depth=depth, learning_rate=LEARNING_RATE,
                  random_state=seed, colsample_bytree=fraction, subsample=1.,
                  reg_lambda=1., min_child_weight=1., n_jobs=2)
    if algorithm == "xgboost":
        from xgboost import Booster, XGBClassifier
        device = json.loads(Booster(params={"device": "cuda", "num_feature": 1}).save_config())["learner"]["generic_param"]["device"]
        if not device.startswith("cuda"):
            raise RuntimeError("No CUDA device before XGBoost training")
        return XGBClassifier(**common, objective="binary:logistic", tree_method="hist", device="cuda")
    from lightgbm import LGBMClassifier
    return LGBMClassifier(
        **common, objective="binary", device_type="gpu", gpu_platform_id=0,
        gpu_use_dp=True, num_leaves=2 ** depth, min_child_samples=1, max_bin=63, verbosity=1
    )


def actual_model(model, algorithm):
    if algorithm == "xgboost":
        booster = model.get_booster()
        device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
        if not device.startswith("cuda"):
            raise RuntimeError(f"XGBoost did not use CUDA: {device}")
        trees = [json.loads(tree) for tree in booster.get_dump(dump_format="json")]

        def shape(node):
            if "leaf" in node:
                return 0, 1
            children = [shape(child) for child in node["children"]]
            return 1 + max(depth for depth, _ in children), sum(leaves for _, leaves in children)
    else:
        booster = model.booster_
        device = booster.params["device_type"]
        if device != "gpu":
            raise RuntimeError(f"LightGBM did not use GPU: {device}")
        trees = [tree["tree_structure"] for tree in booster.dump_model()["tree_info"]]

        def shape(node):
            if "left_child" not in node:
                return 0, 1
            left, right = shape(node["left_child"]), shape(node["right_child"])
            return 1 + max(left[0], right[0]), left[1] + right[1]

    sizes = [shape(tree) for tree in trees]
    return dict(device=device, actual_trees=len(trees), actual_max_depth=max(depth for depth, _ in sizes),
                actual_max_leaves=max(leaves for _, leaves in sizes))


def predict(model, algorithm, x, trees=None):
    if algorithm == "xgboost":
        from xgboost import DMatrix
        return model.get_booster().predict(DMatrix(x), iteration_range=(0, trees or model.n_estimators))
    return model.booster_.predict(x, num_iteration=trees, num_threads=2)


def fit_model(algorithm, component, trees, depth, seed, fold):
    x, y, w = prepared(component, fold)
    model = make_model(algorithm, trees, depth, seed, COMPONENTS[component][2])
    start = time.monotonic()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"(?s).*No visible GPU is found.*")
        warnings.filterwarnings("error", message=r"(?s).*Device is changed from GPU to CPU.*")
        model.fit(x, y, sample_weight=w)
    actual = actual_model(model, algorithm)
    if actual["actual_trees"] != trees or actual["actual_max_depth"] > depth:
        raise RuntimeError(f"Tree budget did not hold: {actual}, expected {trees} at depth {depth}")
    return model, actual, time.monotonic() - start


def result_key(algorithm, component, trees, depth, seed):
    return f"{algorithm}_{component}_{trees}_d{depth}_s{seed}"


def train_grid(algorithm, digest):
    from sklearn.metrics import average_precision_score

    raw, timing, y, folds, schemas = ab_data()
    rows = []
    for component in ("original", "temporal"):
        for depth in DEPTHS:
            for fold in FOLDS:
                valid = folds == fold
                x = inputs(raw.loc[valid], timing.loc[valid], component, schemas, fold)
                for seed in SEEDS:
                    name = result_key(algorithm, component, GRID_ROUNDS[-1], depth, seed)
                    path = ROOT / "grid_jobs" / f"{name}_fold{fold}.json"
                    if path.exists():
                        receipt = read(path)
                        if receipt["protocol_sha256"] != digest:
                            raise ValueError("Capacity grid was recorded under a different protocol")
                    else:
                        print("GPU GRID", name, "fold", fold, flush=True)
                        model, actual, elapsed = fit_model(algorithm, component, GRID_ROUNDS[-1], depth, seed, fold)
                        x_train, y_train, _ = prepared(component, fold)
                        if depth == 3 and fold == 0 and seed == SEEDS[0]:
                            for count in ROUNDS:
                                check, _, _ = fit_model(algorithm, component, count, depth, seed, fold)
                                # GPU parallel reductions can change ties slightly; verify score equality at fixed tolerance.
                                np.testing.assert_allclose(predict(check, algorithm, x), predict(model, algorithm, x, count),
                                                           atol=1e-6, rtol=1e-6)
                        receipt = dict(protocol_sha256=digest, seconds=elapsed, **actual, metrics=[
                            dict(algorithm=algorithm, component=component, depth=depth, fold=fold, seed=seed,
                                 trees=count, training_ap=float(average_precision_score(y_train, predict(model, algorithm, x_train, count))),
                                 **score_metrics(y[valid], predict(model, algorithm, x, count)))
                            for count in GRID_ROUNDS
                        ])
                        write(path, receipt)
                    rows.extend(receipt["metrics"])
    results = pd.DataFrame(rows)
    grid = results.groupby(["algorithm", "component", "depth", "trees"], as_index=False).agg(
        validation_ap=("ap", "mean"), training_ap=("training_ap", "mean"),
        validation_auroc=("auroc", "mean"), validation_brier=("brier", "mean"),
        comparisons=("ap", "size"),
    )
    if len(grid) != 32 or not grid.comparisons.eq(len(FOLDS) * len(SEEDS)).all():
        raise ValueError("Incomplete A/B capacity grid")
    grid.to_csv(ROOT / f"capacity_{algorithm}.csv", index=False)
    results.to_csv(ROOT / f"capacity_{algorithm}_folds.csv", index=False)
    winners = grid.sort_values(["validation_ap", "trees", "depth"], ascending=[False, True, True]).drop_duplicates("component")
    return winners.to_dict("records")


def train_final(algorithm, digest):
    records = []
    specs = [(component, trees, 3) for component in COMPONENTS for trees in ROUNDS]
    selection_path = ROOT / f"{algorithm}_selection.json"
    if selection_path.exists():
        selection = read(selection_path)
        if selection["protocol_sha256"] != digest:
            raise ValueError("Selection used a different protocol")
        specs.extend((r["component"], r["trees"], r["depth"]) for r in selection["winners"])
    for component, trees, depth in dict.fromkeys(specs):
        for seed in SEEDS:
            key = result_key(algorithm, component, trees, depth, seed)
            receipt_path = ROOT / "jobs" / (key + ".json")
            if receipt_path.exists():
                record = read(receipt_path)
                if record["protocol_sha256"] != digest or sha(ML / record["file"]) != record["sha256"]:
                    raise ValueError(f"Invalid frozen checkpoint: {key}")
            else:
                print("GPU FIT", key, flush=True)
                model, actual, elapsed = fit_model(algorithm, component, trees, depth, seed, "final")
                path = ROOT / "models" / (key + ".joblib")
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                joblib.dump(model, tmp)
                tmp.replace(path)
                record = dict(algorithm=algorithm, component=component, trees=trees, depth=depth, seed=seed,
                              file=relative(path), sha256=sha(path), protocol_sha256=digest, seconds=elapsed, **actual)
                write(receipt_path, record)
                print("GPU DONE", key, round(elapsed, 2), flush=True)
            records.append(record)
    if selection_path.exists():
        write(ROOT / f"{algorithm}_frozen.json", dict(protocol_sha256=digest, models=records,
              selection_sha256=sha(selection_path), selection_data="A/B only"))


def load_cases():
    """Read fixed test data only after the caller checks all freeze receipts."""
    legacy = read(P60 / "evaluation.json")["cases"]
    ab_index = pd.read_csv(AB_FOLDS, usecols=["RecordID"]).RecordID
    for case in CASES:
        cache = ML / legacy[case]["file"]
        if sha(cache) != legacy[case]["sha256"]:
            raise ValueError(f"Test-label evidence changed: {case}")
        with np.load(cache, allow_pickle=False) as payload:
            ids, y = payload["ids"], payload["y"]
        raw_file, timing_file = case_paths(case)
        raw, timing = pd.read_parquet(raw_file), pd.read_parquet(timing_file)
        np.testing.assert_array_equal(raw.index, ids)
        np.testing.assert_array_equal(timing.index, ids)
        expected = (782, 91) if case.startswith("eicu_") else (4000, 585)
        if (len(y), int(y.sum())) != expected or (not case.startswith("eicu_") and raw.index.isin(ab_index).any()):
            raise ValueError(f"Cohort size, event total or separation changed: {case}")
        for channel in ("GCS",) if case == "gcs_full" else CHANNELS if case == "six_full" else ():
            if raw[f"{channel}__count"].ne(0).any():
                raise ValueError(f"Incorrect full mask for {case}: {channel}")
        yield case, raw, timing, y


def verify_freezes(digest):
    paths = [ROOT / f"{alg}_frozen.json" for alg in (*ALGORITHMS, "ma")]
    for path in paths:
        frozen = read(path)
        if frozen["protocol_sha256"] != digest or frozen["selection_data"] != "A/B only":
            raise ValueError(f"Invalid freeze manifest: {path}")
        if path.stem != "ma_frozen" and frozen["selection_sha256"] != sha(path.with_name(path.name.replace("_frozen", "_selection"))):
            raise ValueError(f"Selection changed: {path}")
        for row in frozen["models"]:
            if sha(ML / row["file"]) != row["sha256"]:
                raise ValueError(f"Weight hash changed: {row['file']}")


def mix(first, second):
    from scipy.special import expit, logit
    a, b = [logit(np.clip(values, 1e-7, 1 - 1e-7)) for values in (first, second)]
    return expit((a + b) / 2)


def evaluate(algorithm, digest):
    verify_freezes(digest)
    models = read(ROOT / f"{algorithm}_frozen.json")["models"]
    schemas = read(SCHEMA_FILE)["schemas"]
    results = []
    for case, raw, timing, y in load_cases():
        matrices = {layout: inputs(raw, timing, layout, schemas) for layout in ("Full", "Elastic", "original", "temporal")}
        absent = raw["GCS__count"].eq(0).to_numpy()
        scores = {}
        for row in models:
            tag, trees, depth, seed = (row[k] for k in ("component", "trees", "depth", "seed"))
            model = joblib.load(ML / row["file"])
            if algorithm == "xgboost":
                model.set_params(device="cuda")
            scores[tag, trees, depth, seed] = predict(model, algorithm, matrices[COMPONENTS[tag][0]])
        for trees in ROUNDS:
            for seed in SEEDS:
                key = (trees, 3, seed)
                for tag in ("original", "temporal"):
                    scores[tag + "_routed", *key] = np.where(absent, scores[tag + "_blind", *key], scores[tag, *key])
                scores["table_mixed", *key] = mix(scores["temporal_routed", *key], scores["elastic_gcs60", *key])
        for (tag, trees, depth, seed), probabilities in scores.items():
            results.append(dict(algorithm=algorithm, component=tag, trees=trees, depth=depth, seed=seed,
                                cohort=case, **score_metrics(y, probabilities)))
        print("EVALUATED", algorithm, case, len(scores), flush=True)
    pd.DataFrame(results).to_csv(ROOT / f"{algorithm}_per_seed.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("init", "fit", "grid", "evaluate"))
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    args = parser.parse_args()
    digest = protocol()
    if args.stage == "init":
        print("Frozen A/B protocol", digest, flush=True)
        return
    if not args.algorithm:
        parser.error("--algorithm is required for this stage")
    if args.stage == "fit":
        train_final(args.algorithm, digest)
    elif args.stage == "grid":
        winners = train_grid(args.algorithm, digest)
        write(ROOT / f"{args.algorithm}_selection.json", dict(protocol_sha256=digest, winners=winners))
        train_final(args.algorithm, digest)
    else:
        evaluate(args.algorithm, digest)


if __name__ == "__main__":
    main()
