"""Run a disjoint MA-GBT partition and assemble the final freeze from receipts."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from filelock import FileLock

import matched_ma_cuda as ma
from matched_ma_gpu_cache import fit_seeds


def freeze(digest):
    records = []
    for augmented in (False, True):
        for alpha in ma.MA_ALPHAS:
            tag = ma.label(augmented, alpha)
            for seed in ma.SEEDS:
                receipt = ma.ROOT / "ma_jobs" / f"{tag}_s{seed}.json"
                if not receipt.is_file():
                    print("MA jobs still pending", flush=True)
                    return
                rows = ma.read(receipt)
                if {row["trees"] for row in rows} != set(ma.ROUNDS):
                    raise ValueError(f"Wrong tree budgets: {receipt}")
                for row in rows:
                    if (row["component"] != tag or row["seed"] != seed
                            or row["protocol_sha256"] != digest or row["source_sha256"] != ma.sha(ma.__file__)
                            or row["device"] != "cuda" or row["depth"] != 3
                            or ma.sha(ma.ML / row["file"]) != row["sha256"]):
                        raise ValueError(f"Invalid MA-GBT receipt: {receipt}")
                records.extend(rows)
    with FileLock(str(ma.ROOT / "ma_freeze.lock")):
        ma.write(ma.ROOT / "ma_frozen.json", dict(protocol_sha256=digest, selection_data="A/B only", models=records))
    print("All MA-GBT seeds and tree budgets frozen:", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("partition", choices=("plain-off", "augmented-all", "augmented-penalties", "freeze"))
    args = parser.parse_args()
    digest = ma.protocol()
    if args.partition == "plain-off":
        fit_seeds((False, None, digest))
    elif args.partition.startswith("augmented-"):
        check = ma.read(ma.ROOT / "ma_cuda_check.json")
        if check["protocol_sha256"] != digest or check["source_sha256"] != ma.sha(ma.__file__):
            raise ValueError("MA-GBT CUDA split verification changed")
        alphas = ma.MA_ALPHAS if args.partition == "augmented-all" else ma.MA_ALPHAS[1:]
        with FileLock(str(ma.ROOT / "ma_augmented.lock")):
            with ProcessPoolExecutor(max_workers=len(alphas)) as pool:
                list(pool.map(fit_seeds, [(True, alpha, digest) for alpha in alphas]))
            freeze(digest)
    if not args.partition.startswith("augmented-"):
        freeze(digest)
