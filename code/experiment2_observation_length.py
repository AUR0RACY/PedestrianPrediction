"""Experiment 2: Observation Length

Compare different observation lengths using Random Forest.
Prediction horizon is fixed at 1 second.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from experiment1_model_comparison import (
    SEED, load_trajectories, split_video_disjoint, regression_metrics,
)

# Same Random Forest settings as Experiment 1
RF_PARAMS = dict(n_estimators=150, max_depth=None, min_samples_leaf=3,
                 random_state=SEED, n_jobs=-1)
SAMPLE_FPS = 5
PRED_START = 25                  # Last observed sample has index 24 (t=4.8 sec).
PRED_STEPS = 5            # Predict indices 25..29 (5 samples = 1 sec).
OBS_STEPS_LIST = [3, 5, 10, 15]  # 0.6, 1, 2, 3 second windows at 5 Hz.
RELATIVE_TOLERANCE = 0.10   # Pre-declared: at most 10% worse than 3-sec ADE.


def project_file(filename: str) -> Path:
    """Support either project/data/ + project/code/ OR a flat code folder."""
    here = Path(__file__).resolve().parent
    candidates = [here.parent / "data" / filename, here / filename,
                  here.parent / filename]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find {filename}; checked: {candidates}")


def output_dir(folder: str) -> Path:
    here = Path(__file__).resolve().parent
    root = here.parent if here.name.lower() == "code" else here
    return root / "results" / folder


def make_xy(tracks: np.ndarray, observation_steps: int, pred_steps: int):
    """Create observation and prediction samples."""
    observed = tracks[:, PRED_START-observation_steps:PRED_START, :]
    future = tracks[:, PRED_START:PRED_START+pred_steps, :]
    origin = observed[:, -1, :]
    X = (observed - origin[:, None, :]).reshape(len(tracks), -1)
    y = (future - origin[:, None, :]).reshape(len(tracks), -1)
    return X, y, origin, future


def train_evaluate(tracks, split, obs_steps, pred_steps):
    X, y, origin, future = make_xy(tracks, obs_steps, pred_steps)
    train, validation, test = (split[k] for k in ("train", "validation", "test"))
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X[train], y[train])
    scores = {}
    for name, indices in (("validation", validation), ("test", test)):
        pred = model.predict(X[indices]).reshape(-1, pred_steps, 2)
        pred = pred + origin[indices, None, :]
        scores[name] = regression_metrics(future[indices], pred)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    csv_path = args.csv if args.csv else project_file("cleaned_pedestrian.csv")
    out = args.out if args.out else output_dir("experiment2")
    out.mkdir(parents=True, exist_ok=True)

    tracks, meta, skipped = load_trajectories(csv_path)
    split = split_video_disjoint(meta)
    assert tracks.shape[1] >= PRED_START + PRED_STEPS
    print(f"Valid trajectories: {len(tracks)}, videos: {meta['group_video'].nunique()}")
    print("Splits:", {name: len(rows) for name, rows in split.items()})
    print("Skipped:", skipped)

    records = []
    for steps in OBS_STEPS_LIST:
        scores = train_evaluate(tracks, split, steps, PRED_STEPS)
        record = {"Observation_s": steps / SAMPLE_FPS,
                  "Observation_steps": steps, "Prediction_s": 1.0,
                  "Validation_ADE_px": scores["validation"]["ADE_px"],
                  "Validation_FDE_px": scores["validation"]["FDE_px"],
                  "Validation_RMSE_px": scores["validation"]["RMSE_px"],
                  "Test_ADE_px": scores["test"]["ADE_px"],
                  "Test_FDE_px": scores["test"]["FDE_px"],
                  "Test_RMSE_px": scores["test"]["RMSE_px"],
                  "Test_Tracks": len(split["test"])}
        records.append(record)
        print(f"History {steps/5:g}s: validation ADE={record['Validation_ADE_px']:.2f}, "
              f"test ADE={record['Test_ADE_px']:.2f} px")
    results = pd.DataFrame(records)

    # Selection uses validation data only. The 3-sec reference is pre-declared.
    reference = results["Validation_ADE_px"].min()
    allowed = reference * 1.10
    meets = results["Validation_ADE_px"] <= allowed
    selected = results.loc[meets].sort_values("Observation_steps").iloc[0]
    selected_steps = int(selected.Observation_steps)
    results["Acceptable_on_validation"] = meets
    results["Selected"] = results.Observation_steps == selected_steps
    results.to_csv(out / "experiment2_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(results.Observation_s, results.Validation_ADE_px, "o-", label="Validation ADE")
    ax.plot(results.Observation_s, results.Test_ADE_px, "s--", label="Test ADE (report only)")
    ax.axhline(allowed, linestyle=":", color="gray", label="Validation tolerance")
    ax.set(xlabel="Observation length (seconds)", ylabel="ADE (pixels)",
           title="Experiment 2: observation length")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "experiment2_ade.png", dpi=200)
    plt.close(fig)

    config = {
        "experiment": 2, "model": "Random Forest", "rf_params": RF_PARAMS,
        "model_selection": "lowest Experiment 1 validation ADE",
        "video_split": "Same GroupShuffleSplit(seed=42) as Experiment 1",
        "pred_start_sample_index": PRED_START,
        "observation_s": [v / SAMPLE_FPS for v in OBS_STEPS_LIST],
        "prediction_s": 1.0,
        "tolerance_definition": "Validation ADE <= 1.10 * validation ADE at 3 seconds",
        "reference_validation_ade_px": reference,
        "max_acceptable_validation_ade_px": allowed,
        "selected_observation_steps": selected_steps,
        "selected_observation_s": selected_steps / SAMPLE_FPS,
        "selection_basis": "Validation only; test results are not used to select history.",
        "csv": str(csv_path.resolve()),
        "n_trajectories": len(tracks),
    }
    (out / "experiment2_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(
        f"Observation: {steps / SAMPLE_FPS:g}s, "
        f"Validation ADE: {record['Validation_ADE_px']:.2f}, "
        f"Test ADE: {record['Test_ADE_px']:.2f}"
    )
    print("Files saved to:", out.resolve())


if __name__ == "__main__":
    main()

