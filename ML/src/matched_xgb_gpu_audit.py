"""Audit native-NaN XGBoost trees using the text format, which preserves infinite cutoffs."""
import json

import matched_boosting_gpu as experiment


def actual_model(model, algorithm):
    if algorithm != "xgboost":
        raise ValueError("This entry point is specific to XGBoost")
    booster = model.get_booster()
    device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    if not device.startswith("cuda"):
        raise RuntimeError(f"XGBoost did not use CUDA: {device}")
    trees = [tree.splitlines() for tree in booster.get_dump()]
    depths = [max(len(line) - len(line.lstrip("\t")) for line in tree) for tree in trees]
    leaves = [sum("leaf=" in line for line in tree) for tree in trees]
    return dict(device=device, actual_trees=len(trees), actual_max_depth=max(depths), actual_max_leaves=max(leaves))


if __name__ == "__main__":
    experiment.actual_model = actual_model
    experiment.main()
