import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ml import config


def _block_coords(block_id: str):
    lat_bin, lon_bin = block_id.split("_")
    return float(lat_bin), float(lon_bin)


def _buffer_ring(test_blocks: set, all_blocks: set, ring: int = config.SPATIAL_BLOCK_BUFFER_RING) -> set:
    test_coords = {_block_coords(b) for b in test_blocks}
    step = config.SPATIAL_BLOCK_SIZE_DEG
    buffer_blocks = set()
    for b in all_blocks:
        if b in test_blocks:
            continue
        lat, lon = _block_coords(b)
        for tlat, tlon in test_coords:
            if abs(lat - tlat) <= ring * step + 1e-6 and abs(lon - tlon) <= ring * step + 1e-6:
                buffer_blocks.add(b)
                break
    return buffer_blocks


def _raw_spatial_folds(block_ids, k: int, seed: int):
    unique_blocks = np.array(sorted(set(block_ids)))
    coords = np.array([_block_coords(b) for b in unique_blocks])
    labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(coords)
    return [set(unique_blocks[labels == i]) for i in range(k)], coords, unique_blocks


def spatial_folds(block_ids, k: int = config.N_SPATIAL_FOLDS, seed: int = config.SEED,
                    block_positive_counts: dict = None, min_fold_positives: int = 1000):
    folds, coords, unique_blocks = _raw_spatial_folds(block_ids, k, seed)
    if block_positive_counts is None:
        return folds

    coord_by_block = dict(zip(unique_blocks, coords))
    fold_positive_counts = [sum(block_positive_counts.get(b, 0) for b in f) for f in folds]

    degenerate = [i for i, c in enumerate(fold_positive_counts) if c < min_fold_positives]
    if not degenerate:
        return folds

    healthy = [i for i in range(k) if i not in degenerate]
    assert healthy, "every spatial fold is degenerate -- min_fold_positives is too strict or data is broken"

    for i in degenerate:
        for block in list(folds[i]):
            block_coord = coord_by_block[block]
            # nearest HEALTHY fold by min distance to any of its member blocks
            best_fold, best_dist = None, np.inf
            for h in healthy:
                fold_coords = np.array([coord_by_block[b] for b in folds[h]])
                dist = np.linalg.norm(fold_coords - block_coord, axis=1).min()
                if dist < best_dist:
                    best_dist, best_fold = dist, h
            folds[i].discard(block)
            folds[best_fold].add(block)
        print(f"  spatial_folds: fold {i} was degenerate ({fold_positive_counts[i]} positive rows total) "
              f"-- its blocks were reassigned to nearest healthy folds")

    return [f for f in folds if f]  # degenerate folds are now empty -- drop them


def compute_block_positive_counts(df: pd.DataFrame, target_col: str = f"label_w{config.PRIMARY_LABEL_WINDOW}") -> dict:
    return df.groupby("block_id")[target_col].sum().to_dict()


def temporal_split(df: pd.DataFrame):
    train_mask = df["year"] < config.HOLDOUT_YEAR
    test_mask = df["year"] == config.HOLDOUT_YEAR
    return train_mask, test_mask


def spatial_split(df: pd.DataFrame, folds, fold_idx: int):
    all_blocks = set(df["block_id"].unique())
    test_blocks = folds[fold_idx]
    buffer_blocks = _buffer_ring(test_blocks, all_blocks)
    train_blocks = all_blocks - test_blocks - buffer_blocks

    train_mask = df["block_id"].isin(train_blocks)
    test_mask = df["block_id"].isin(test_blocks)
    return train_mask, test_mask


def spatio_temporal_split(df: pd.DataFrame, folds):
    test_blocks = folds[0]
    all_blocks = set(df["block_id"].unique())
    buffer_blocks = _buffer_ring(test_blocks, all_blocks)
    train_blocks = all_blocks - test_blocks - buffer_blocks

    train_mask = df["block_id"].isin(train_blocks) & (df["year"] < config.HOLDOUT_YEAR)
    test_mask = df["block_id"].isin(test_blocks) & (df["year"] == config.HOLDOUT_YEAR)
    return train_mask, test_mask


def calibration_split(df: pd.DataFrame, folds):
    train_mask, test_mask = spatio_temporal_split(df, folds)
    calib_blocks = folds[1]
    calib_mask = df["block_id"].isin(calib_blocks) & (df["year"] < config.HOLDOUT_YEAR)
    fit_train_mask = train_mask & ~calib_mask
    return fit_train_mask, calib_mask, test_mask


if __name__ == "__main__":
    dataset = pd.read_parquet(config.DATA_DIR / "dataset_full.parquet",
                                columns=["block_id", "year", f"label_w{config.PRIMARY_LABEL_WINDOW}"])
    block_positive_counts = compute_block_positive_counts(dataset)
    folds = spatial_folds(dataset["block_id"].unique(), block_positive_counts=block_positive_counts)
    print(f"{len(folds)} spatial folds, sizes: {[len(f) for f in folds]}")

    train_mask, test_mask = temporal_split(dataset)
    print(f"\nTemporal: train={train_mask.sum()}, test={test_mask.sum()}")

    train_mask, test_mask = spatial_split(dataset, folds, fold_idx=0)
    print(f"Spatial (fold 0 held out): train={train_mask.sum()}, test={test_mask.sum()}, "
          f"buffer-excluded={len(dataset) - train_mask.sum() - test_mask.sum()}")

    train_mask, test_mask = spatio_temporal_split(dataset, folds)
    print(f"Spatio-temporal (deciding regime): train={train_mask.sum()}, test={test_mask.sum()}")

    fit_train_mask, calib_mask, test_mask = calibration_split(dataset, folds)
    print(f"With calibration carved out: fit_train={fit_train_mask.sum()}, "
          f"calib={calib_mask.sum()}, test={test_mask.sum()}")
