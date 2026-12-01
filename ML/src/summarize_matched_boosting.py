"""Build verified aggregate tables and the A/B capacity figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from matched_boosting_gpu import (
    ALGORITHMS, CASES, COMPONENTS, DEPTHS, GRID_ROUNDS, MA_ALPHAS,
    METRICS, ROOT, ROUNDS, SEEDS, protocol, read, verify_freezes,
)

NAMES = {
    "full": "Full（中位數補值）", "elastic": "Elastic",
    "full_gcs60": "Full＋GCS 增強", "elastic_gcs60": "Elastic＋GCS 增強",
    "original": "原特徵（原生 NaN）", "temporal": "時間窗",
    "original_blind": "原特徵 GCS 專用模型", "temporal_blind": "時間窗 GCS 專用模型",
    "full_allcols": "Full（全欄）", "full_gcs60_allcols": "Full＋GCS 增強（全欄）",
    "original_routed": "原特徵＋GCS 分流", "temporal_routed": "時間窗＋GCS 分流",
    "table_mixed": "表格混合",
    "ma_plain_off": "無增強／無懲罰", "ma_plain_weak": "無增強／弱懲罰",
    "ma_plain_strong": "無增強／強懲罰", "ma_gcs60_off": "GCS 增強／無懲罰",
    "ma_gcs60_weak": "GCS 增強／弱懲罰", "ma_gcs60_strong": "GCS 增強／強懲罰",
}
COHORTS = dict(zip(CASES, ("Set C 未遮蔽", "Set C GCS 全遮", "Set C 六項全遮",
                         "eICU Demo 整點", "eICU Demo 原始間隔"), strict=True))
MODELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "ma_gbt": "MA-GBT"}
KEYS = ["algorithm", "component", "trees", "depth", "cohort"]


def load_results():
    raw = pd.concat([pd.read_csv(ROOT / f"{a}_per_seed.csv") for a in (*ALGORITHMS, "ma")], ignore_index=True)
    if raw.duplicated(KEYS + ["seed"]).any():
        raise ValueError("Duplicate test metrics")
    if not raw.groupby(KEYS).seed.agg(lambda x: tuple(sorted(x))).apply(lambda x: x == SEEDS).all():
        raise ValueError("Incorrect five-seed coverage")
    for algorithm in ALGORITHMS:
        expected = {*COMPONENTS, "original_routed", "temporal_routed", "table_mixed"}
        rows = raw[raw.algorithm.eq(algorithm) & raw.depth.eq(3) & raw.trees.isin(ROUNDS)]
        if set(rows.component) != expected or len(rows) != len(expected) * len(ROUNDS) * len(SEEDS) * len(CASES):
            raise ValueError(f"Incomplete matched results: {algorithm}")
    if raw.algorithm.eq("ma_gbt").sum() != 2 * len(MA_ALPHAS) * len(ROUNDS) * len(SEEDS) * len(CASES):
        raise ValueError("Incomplete MA-GBT")
    summary = summarize(raw, KEYS)
    raw.to_csv(ROOT / "test_metrics_per_seed.csv", index=False)
    summary.to_csv(ROOT / "test_metrics_mean_sd.csv", index=False)
    return raw, summary


def summarize(raw, keys):
    summary = raw.groupby(keys)[list(METRICS)].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(i).strip("_") for i in summary.columns]
    return summary


def paired(raw, first, second, keys, dimension, filename):
    a = raw[raw[dimension].eq(first)].set_index(keys)
    b = raw[raw[dimension].eq(second)].set_index(keys)
    intersection = a.index.intersection(b.index)
    delta = (b.loc[intersection, list(METRICS)] - a.loc[intersection, list(METRICS)]).reset_index()
    summarize(delta, keys[:-1]).to_csv(ROOT / filename, index=False)


def grid_figure(grid):
    fig, axes = plt.subplots(4, 2, figsize=(10.6, 10.5), sharex=True, layout="constrained")
    colors = ("#089e85", "#275a9a", "#d57e24", "#b44953")
    for index, ((algorithm, component), rows) in enumerate(grid.groupby(["algorithm", "component"], sort=False)):
        name = f"{MODELS[algorithm]} | {'Original summaries' if component == 'original' else 'Time windows'}"
        for ax, field, title in zip(axes[index], ("training_ap", "validation_ap"), ("Training", "Validation"), strict=True):
            for depth, color in zip(DEPTHS, colors, strict=True):
                subset = rows[rows.depth.eq(depth)].sort_values("trees")
                ax.plot(subset.trees, subset[field], label=f"Depth {depth}", color=color, marker="o")
            ax.set_title(f"{name} | {title}", fontsize=9, loc="left")
            ax.set_xticks(GRID_ROUNDS)
            ax.set_ylabel("AP")
            ax.grid(axis="y", color="#dee5ed", linewidth=.7)
    axes[0, 1].legend(ncol=4, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Trees")
    fig.suptitle("Tree count and depth on the original A/B folds", fontsize=14, fontweight="bold")
    fig.savefig(ROOT / "ab_tree_capacity.png", dpi=190)
    plt.close(fig)


def write_report(raw, summary, grid):
    lines = [
        "# 相同樹數與深度的 GPU 對照", "",
        "A+B 使用固定特徵、遮蔽與分流規則。完整樹數與深度網格只在 A+B 驗證，固定 300／650 棵對照及網格入選版本於凍結後重評估 Set C 和 eICU Demo。兩份測試資料曾用於既有研究。", "",
        "表中為五個種子各自評分後的平均 ± 樣本標準差。分流每筆使用一支模型。表格混合每筆使用兩支同樹數模型的 log-odds 各半。", "",
        "樹深對照固定最大深度 3、學習率 0.05 和完整列抽樣。XGBoost 與 LightGBM 的主對照每棵抽取 90% 欄位，另有全欄版本供 MA-GBT 對照。435 欄原特徵和 575 欄時間窗特徵均為類別展開前的欄數。", "",
        "XGBoost 使用 CUDA hist，LightGBM 使用 NVIDIA OpenCL GPU trainer。LightGBM 設定分箱 63，XGBoost 沿用 CUDA hist 的分箱設定。MA-GBT 使用作者實作，把候選切分分數和路由運算移到 CUDA。GPU 訓練後依同一指標函式計算 AP、AUROC 和 Brier。", "",
        "Set C 有 4,000 筆、585 例死亡。eICU Demo 的兩種時間設定都使用 782 筆、91 例死亡的同一批住院樣本。六項全遮包括 GCS、乳酸、MAP、鎂、尿量和機械通氣。", "",
        "## A/B 網格", "",
        "| 演算法 | 輸入 | 入選樹數 | 深度 | 訓練 AP | 驗證 AP |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for algorithm in ALGORITHMS:
        for row in read(ROOT / f"{algorithm}_selection.json")["winners"]:
            values = (MODELS[algorithm], NAMES[row["component"]], row["trees"], row["depth"],
                      f'{row["training_ap"]:.5f}', f'{row["validation_ap"]:.5f}')
            lines.append("| " + " | ".join(map(str, values)) + " |")
    lines.extend(("", "| 演算法 | 輸入 | 深度 3、300 → 650 棵訓練 AP | 同條件驗證 AP |",
                  "| --- | --- | ---: | ---: |"))
    subset = grid[grid.depth.eq(3) & grid.trees.isin(ROUNDS)]
    for (algorithm, component), group in subset.groupby(["algorithm", "component"], sort=False):
        first, second = tuple(group.sort_values("trees").itertuples(index=False))
        lines.append(f"| {MODELS[algorithm]} | {NAMES[component]} | "
                     f"{first.training_ap:.5f} → {second.training_ap:.5f} | "
                     f"{first.validation_ap:.5f} → {second.validation_ap:.5f} |")
    lines.extend(("", "[完整網格](ab_capacity_all.csv) · [容量曲線](ab_tree_capacity.png)", ""))
    for case in CASES:
        lines.extend((f"## {COHORTS[case]}", "",
                      "| 演算法 | 版本 | 樹數 | 深度 | AP ↑ | AUROC ↑ | Brier ↓ |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"))
        for row in summary[summary.cohort.eq(case)].itertuples(index=False):
            values = [MODELS[row.algorithm], NAMES[row.component], row.trees, row.depth]
            values.extend(f"{getattr(row, m+'_mean'):.5f} ± {getattr(row, m+'_std'):.5f}" for m in METRICS)
            lines.append("| " + " | ".join(map(str, values)) + " |")
        lines.append("")
    lines.extend(("## MA-GBT 補值依賴", "",
                  "ρ 是至少在一棵樹的實際預測路徑用到補值欄位的樣本比例。下表在相同增強、樹數、測試情境和種子下，以無懲罰版本為基準計算差值。AP 差值為正代表改善，ρ 差值為負代表補值依賴下降。", "",
                  "| 情境 | 版本 | 樹數 | ρ 平均 | AP 差值平均 | ρ 差值平均 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"))
    ma = raw[raw.algorithm.eq("ma_gbt")].copy()
    ma["augmentation"] = ma.component.str.split("_").str[1]
    controls = ma[ma.component.str.endswith("_off")]
    pairs = ma.merge(controls, on=["augmentation", "trees", "cohort", "seed"],
                     suffixes=("", "_control"), validate="many_to_one")
    pairs["delta_ap"] = pairs.ap - pairs.ap_control
    pairs["delta_rho"] = pairs.rho - pairs.rho_control
    if len(pairs) != len(ma):
        raise ValueError("Incomplete MA-GBT paired reliance comparison")
    for (case, component, trees), group in pairs.groupby(["cohort", "component", "trees"], sort=False):
        lines.append(f"| {COHORTS[case]} | {NAMES[component]} | {trees} | {group.rho.mean():.5f} | "
                     f"{group.delta_ap.mean():+.5f} | {group.delta_rho.mean():+.5f} |")
    lines.append("")
    (ROOT / "tree_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    verify_freezes(protocol())
    raw, summary = load_results()
    grid = pd.concat([pd.read_csv(ROOT / f"capacity_{a}.csv") for a in ALGORITHMS], ignore_index=True)
    if len(grid) != 64:
        raise ValueError("Incomplete combined A/B grid")
    grid.to_csv(ROOT / "ab_capacity_all.csv", index=False)
    main = raw[raw.depth.eq(3) & raw.trees.isin(ROUNDS)]
    paired(main, "xgboost", "lightgbm", ["component", "trees", "depth", "cohort", "seed"], "algorithm", "lightgbm_minus_xgboost.csv")
    paired(main, 300, 650, ["algorithm", "component", "depth", "cohort", "seed"], "trees", "650_minus_300.csv")
    grid_figure(grid)
    write_report(raw, summary, grid)
