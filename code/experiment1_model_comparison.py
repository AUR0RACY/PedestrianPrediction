"""CS9548 Experiment 1 — five-model pedestrian trajectory comparison.

Input: cleaned_pedestrian(1).csv with 181 consecutive 30-FPS frames per track.
Question: Which model predicts future pedestrian image-plane positions best?
Fixed setting: 3 s history (15 positions at 5 Hz), next 1 s (5 positions).
The last 3 s before t=5 s are used (t=2.0,...,4.8), predicting
positions at t=5.0,...,5.8. Times are relative to each track's first frame.

Use: python experiment1_model_comparison.py
Optional: python experiment1_model_comparison.py --csv path/to/data.csv --out results/e1
"""
from __future__ import annotations

import argparse
import json
import platform
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Make image files without a Jupyter/display backend.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

SEED = 42
ORIGINAL_FPS = 30
SAMPLE_FPS = 5
STEP = ORIGINAL_FPS // SAMPLE_FPS  # 6 original frames per sampled position
OBS_STEPS = 15  # 3 seconds at 5 Hz
PRED_STEPS = 5  # 1 second at 5 Hz
OBS_START = 10  # relative sample time 2.0 s
OBS_END = OBS_START + OBS_STEPS  # exclusive: index 25
TARGET_START = OBS_END
TARGET_END = TARGET_START + PRED_STEPS  # exclusive: index 30
EXPECTED_RAW_LENGTH = 181
KEYS = ["set_id", "video_id", "ped_id", "segment_id"]
REQUIRED = KEYS + ["frame", "x", "y"]


def load_trajectories(csv_path: Path):
    df = pd.read_csv(csv_path, dtype={"set_id": str, "video_id": str, "ped_id": str, "segment_id": str})
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
    if df[REQUIRED].isna().any().any():
        raise ValueError("Input has missing values in required columns.")

    trajectories, records = [], []
    skipped = {"not_181_frames": 0, "nonconsecutive": 0, "wrong_5hz_interval": 0}
    for key, group in df.groupby(KEYS, sort=True, dropna=False):
        group = group.sort_values("frame")
        frames = group["frame"].to_numpy(dtype=np.int64)
        if len(frames) != EXPECTED_RAW_LENGTH:
            skipped["not_181_frames"] += 1
            continue
        if not np.all(np.diff(frames) == 1):
            skipped["nonconsecutive"] += 1
            continue
        sampled_frames = frames[::STEP]
        sampled_xy = group[["x", "y"]].to_numpy(dtype=float)[::STEP]
        if not np.all(np.diff(sampled_frames) == STEP):
            skipped["wrong_5hz_interval"] += 1
            continue
        if len(sampled_xy) < TARGET_END:
            raise RuntimeError("Valid track unexpectedly too short for the target window")
        trajectories.append(sampled_xy)
        records.append({**dict(zip(KEYS, key)), "first_frame": int(frames[0]),
                        "group_video": str(key[0]) + "/" + str(key[1])})

    if not trajectories:
        raise ValueError("No valid continuous 181-frame tracks found.")
    arr = np.stack(trajectories)
    return arr, pd.DataFrame(records), skipped


def split_video_disjoint(metadata):
    # Splits are by unique (set_id,video_id), not by overlapping individual rows.
    idx = np.arange(len(metadata))
    groups = metadata["group_video"].to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, holdout_idx = next(outer.split(idx, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(inner.split(holdout_idx, groups=groups[holdout_idx]))
    partitions = {"train": train_idx, "validation": holdout_idx[val_rel],
                  "test": holdout_idx[test_rel]}
    group_sets = {k: set(groups[v]) for k, v in partitions.items()}
    assert not (group_sets["train"] & group_sets["validation"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["validation"] & group_sets["test"])
    return partitions


def make_features(trajectories):
    observed = trajectories[:, OBS_START:OBS_END, :]
    target = trajectories[:, TARGET_START:TARGET_END, :]
    origin = observed[:, -1, :]  # last available observation only
    X = (observed - origin[:, None, :]).reshape(len(observed), -1)
    y = (target - origin[:, None, :]).reshape(len(target), -1)
    return X, y, origin, observed, target


def constant_position(observed):
    return np.repeat(observed[:, -1:, :], PRED_STEPS, axis=1)


def constant_velocity(observed):
    # Average velocity over the observed interval; estimated from history only.
    v_per_step = (observed[:, -1, :] - observed[:, 0, :]) / (OBS_STEPS - 1)
    k = np.arange(1, PRED_STEPS + 1, dtype=float)[None, :, None]
    return observed[:, -1:, :] + k * v_per_step[:, None, :]


def regression_metrics(true_positions, pred_positions):
    if true_positions.shape != pred_positions.shape:
        raise ValueError("Predicted and actual arrays have different shapes")
    error = pred_positions - true_positions
    distances = np.linalg.norm(error, axis=2)
    # ADE: mean Euclidean displacement (over tracks and prediction times).
    ade = float(distances.mean())
    # FDE: mean Euclidean displacement at final predicted time.
    fde = float(distances[:, -1].mean())
    # Spatial RMSE: sqrt(mean squared Euclidean displacement), in pixels.
    rmse = float(np.sqrt(np.mean(np.sum(error ** 2, axis=2))))
    return {"ADE_px": ade, "FDE_px": fde, "RMSE_px": rmse}


def get_candidates():
    # Tuning is deliberately small for a two-person course project. All
    # choices use ONLY validation ADE; the test set is never used for tuning.
    return {
        "Linear Regression": [("OLS", make_pipeline(StandardScaler(), LinearRegression()))],
        "Random Forest": [
            (str(p), RandomForestRegressor(random_state=SEED, n_jobs=-1, **p))
            for p in ParameterGrid({"n_estimators": [150], "max_depth": [10, None],
                                    "min_samples_leaf": [1, 3]})
        ],
        "MLP": [
            (str(p), TransformedTargetRegressor(
                regressor=make_pipeline(StandardScaler(), MLPRegressor(
                    hidden_layer_sizes=p["hidden_layer_sizes"], alpha=p["alpha"],
                    activation="relu", solver="adam", early_stopping=True,
                    validation_fraction=0.15, n_iter_no_change=20,
                    max_iter=500, random_state=SEED)),
                transformer=StandardScaler()))
            for p in ParameterGrid({"hidden_layer_sizes": [(32,), (64, 32)],
                                    "alpha": [0.001, 0.1]})
        ],
    }


def plot_example(observed, target, pred_dict, path):
    # A fixed test example; not necessarily the best or most representative.
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(observed[:, 0], observed[:, 1], "o-", label="Observed (3 s)", linewidth=2)
    ax.plot(target[:, 0], target[:, 1], "ko-", label="Actual next 1 s", linewidth=2)
    for name, positions in pred_dict.items():
        ax.plot(positions[:, 0], positions[:, 1], "o--", markersize=3, label=name)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title("Test pedestrian: observed, actual and predicted trajectory")
    ax.invert_yaxis()  # image-coordinate y increases downward
    ax.axis("equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_comparison(results, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(results["Model"], results["ADE_px"])
    ax.set_ylabel("Test ADE (pixels; lower is better)")
    ax.set_title("Experiment 1: model comparison")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parent / "cleaned_pedestrian(1).csv")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "experiment1_results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    trajectories, meta, skipped = load_trajectories(args.csv)
    splits = split_video_disjoint(meta)
    X, y_relative, origins, observed, target = make_features(trajectories)
    print(f"Loaded {len(trajectories)} valid 181-frame trajectories from {meta['group_video'].nunique()} videos")
    print("Skipped:", skipped)
    print("X shape:", X.shape, "y shape:", y_relative.shape)
    print("Window: observed t=2.0..4.8 s; predicted t=5.0..5.8 s (5-Hz sample grid)")
    for k, ids in splits.items():
        print(f"{k}: {len(ids)} tracks, {meta.iloc[ids]['group_video'].nunique()} videos")

    meta = meta.copy()
    meta["split"] = ""
    for name, ids in splits.items():
        meta.loc[ids, "split"] = name
    meta.to_csv(args.out / "split_manifest.csv", index=False)

    train, val, test = (splits[k] for k in ["train", "validation", "test"])
    results, predictions, choices = [], [], {}
    example_pred = {}

    # Both physics-based baselines use exactly the same validation/test tracks.
    for name, prediction_fn in [
        ("Constant Position", constant_position),
        ("Constant Velocity", constant_velocity),
    ]:
        val_pred = prediction_fn(observed[val])
        test_pred = prediction_fn(observed[test])
        val_metrics = regression_metrics(target[val], val_pred)
        test_metrics = regression_metrics(target[test], test_pred)
        results.append({"Model": name, "Validation_ADE_px": val_metrics["ADE_px"],
                        **test_metrics, "Configuration": "No training required",
                        "Test_Tracks": len(test),
                        "Test_Videos": meta.iloc[test]["group_video"].nunique()})
        predictions.append((name, test_pred))
        example_pred[name] = test_pred[0]
        print(name, "test:", test_metrics)

    for name, candidates in get_candidates().items():
        best = None
        for label, candidate in candidates:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning,
                                        message=".*X does not have valid feature names.*")
                candidate.fit(X[train], y_relative[train])
            val_relative_pred = candidate.predict(X[val]).reshape(-1, PRED_STEPS, 2)
            val_pred = val_relative_pred + origins[val, None, :]
            val_ade = regression_metrics(target[val], val_pred)["ADE_px"]
            print(f"  {name}: {label}; validation ADE={val_ade:.3f}")
            if best is None or val_ade < best[0]:
                best = (val_ade, label, candidate)
        best_val, best_label, best_estimator = best
        # Keep fitted estimator trained on train only. No test tuning.
        test_rel_pred = best_estimator.predict(X[test]).reshape(-1, PRED_STEPS, 2)
        test_pred = test_rel_pred + origins[test, None, :]
        test_metrics = regression_metrics(target[test], test_pred)
        results.append({"Model": name, "Validation_ADE_px": best_val,
                        **test_metrics, "Configuration": best_label,
                        "Test_Tracks": len(test),
                        "Test_Videos": meta.iloc[test]["group_video"].nunique()})
        predictions.append((name, test_pred))
        example_pred[name] = test_pred[0]
        choices[name] = best_label
        print(name, "test:", test_metrics)

    results_df = pd.DataFrame(results).sort_values("ADE_px").reset_index(drop=True)
    results_df.to_csv(args.out / "experiment1_metrics.csv", index=False)
    print("\nTable I — Overall prediction performance (test):")
    print(results_df[["Model", "ADE_px", "FDE_px", "RMSE_px"]].to_string(index=False,
          float_format=lambda number: f"{number:.3f}"))
    print("\nLowest test ADE:", results_df.iloc[0]["Model"],
          "(descriptive result; validation should guide formal selection for E2)")

    for name, pred in predictions:
        safe_name = name.lower().replace(" ", "_")
        rows = []
        for k, idx in enumerate(test):
            for h in range(PRED_STEPS):
                rows.append({**meta.iloc[idx][KEYS].to_dict(),
                             "future_step": h + 1,
                             "actual_x": target[idx, h, 0], "actual_y": target[idx, h, 1],
                             "pred_x": pred[k, h, 0], "pred_y": pred[k, h, 1]})
        pd.DataFrame(rows).to_csv(args.out / f"predictions_{safe_name}.csv", index=False)

    plot_example(observed[test[0]], target[test[0]], example_pred,
                 args.out / "trajectory_example.png")
    plot_comparison(results_df, args.out / "ade_comparison.png")

    summary = {
        "input_csv": str(args.csv.resolve()), "raw_frames_per_track": EXPECTED_RAW_LENGTH,
        "source_fps": ORIGINAL_FPS, "sample_fps": SAMPLE_FPS,
        "history_steps": OBS_STEPS, "forecast_steps": PRED_STEPS,
        "history_times_s": [2.0, 4.8], "forecast_times_s": [5.0, 5.8],
        "note": "15 input samples and 5 future samples at 5 Hz; image-plane pixels",
        "split_seed": SEED, "data_skipped": skipped,
        "n_trajectories": len(trajectories),
        "counts": {k: {"tracks": int(len(v)),
                        "videos": int(meta.iloc[v]["group_video"].nunique())}
                   for k, v in splits.items()},
        "selection_metric": "Validation ADE for model settings, test ADE descriptive comparison",
        "rmse_definition": "sqrt(mean over tracks and steps of ((dx)^2 + (dy)^2))",
        "chosen_configurations": choices,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
    (args.out / "experiment_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved results in:", args.out.resolve())


if __name__ == "__main__":
    main()
