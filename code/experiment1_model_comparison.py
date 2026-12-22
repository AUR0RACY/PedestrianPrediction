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

SEED = 30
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

    # Validate data set. If dataset is polluted by missing data, then stop immediately.
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
    if df[REQUIRED].isna().any().any():
        raise ValueError("Input has missing values in required columns.")

    # Initialize lists to store trajectories and metadata
    # We make sure that the same indice stores data for the same person
    trajectories = []
    records = []

    # Group data by KEYS
    # Key means the ["set_id", "video_id", "ped_id", "segment_id"] to that set of data
    # Group meams the selected dataframe
    # The purpose of this step is to extract coordinates and downsample to 5 Hz
    for key, group in df.groupby(KEYS):
        xy = group[["x", "y"]].to_numpy()
        trajectories.append(xy[::STEP])

        # Store trajectory metadata.
        record = dict(zip(KEYS, key))
        record["group_video"] = f"{key[0]}/{key[1]}"
        records.append(record)

    return np.stack(trajectories), pd.DataFrame(records)


def split_video_disjoint(metadata):
    # Splits are by unique (set_id,video_id), not by overlapping individual rows.
    idx = np.arange(len(metadata))
    groups = metadata["group_video"].to_numpy()

    # First split: 70% training and 30% holdout
    first_split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, holdout_idx = next(first_split.split(idx, groups=groups))

    # Second split: divide holdout into validation and testing.
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(second_split.split(holdout_idx, groups=groups[holdout_idx]))

    # Pack the splited indiced into three different sets
    # And we need to ensure their data is not overlapped
    partitions = {"train": train_idx, "validation": holdout_idx[val_rel],
                  "test": holdout_idx[test_rel]}
    group_sets = {k: set(groups[v]) for k, v in partitions.items()}
    assert not (group_sets["train"] & group_sets["validation"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["validation"] & group_sets["test"])
    return partitions

def make_features(trajectories, obs_steps, pred_steps, prediction_start):
    # This function can be reused by all three experiments
    # We just need to change the time stamps to test different windows
    # Define observation and prediction windows
    obs_start = prediction_start - obs_steps
    pred_end = prediction_start + pred_steps

    # Check that both windows are within the trajectory
    # If not stop immdieatley
    if obs_steps <= 0 or pred_steps <= 0:
        raise ValueError("Observation and prediction steps must be positive.")

    if obs_start < 0 or pred_end > trajectories.shape[1]:
        raise ValueError("Invalid observation or prediction window.")

    # Extract observation and prediction coordinates.
    observed = trajectories[:, obs_start:prediction_start, :]
    target = trajectories[:, prediction_start:pred_end, :]

    # Use the last observed position as the origin.
    origin = observed[:, -1, :]

    # Convert absolute coordinates to relative coordinates.
    relative_observed = observed - origin[:, None, :]
    relative_target = target - origin[:, None, :]

    # Flatten coordinates into model inputs and targets.
    X = relative_observed.reshape(len(observed), -1)
    y = relative_target.reshape(len(target), -1)

    return X, y, origin, observed, target


def constant_position(observed):
    # What if pedestrian will not move and just stay at where they were
    return np.repeat(observed[:, -1:, :], PRED_STEPS, axis=1)


def constant_velocity(observed):
    # Average velocity over the observed interval; estimated from history only.
    v_per_step = (observed[:, -1, :] - observed[:, 0, :]) / (OBS_STEPS - 1)
    k = np.arange(1, PRED_STEPS + 1, dtype=float)[None, :, None]
    return observed[:, -1:, :] + k * v_per_step[:, None, :]


def regression_metrics(true_positions, pred_positions):
    # This is how we evaluate our model
    # We chose three values, ADE, FDE, RMSE, to score our model
    # It can be resued in future experiment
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
    # All choices use ONLY validation ADE; the test set is never used for tuning.
    # We are not doning tuning right now; If there is any abnormal pattern, tuning will be introduce.
    return {
        "Linear Regression": [("OLS", make_pipeline(StandardScaler(), LinearRegression()))],
        "Random Forest": [
            (str(p), RandomForestRegressor(random_state=SEED, n_jobs=-1, **p))
            for p in ParameterGrid({"n_estimators": [150], "max_depth": [10, 100, None],
                                    "min_samples_leaf": [1, 2, 3]})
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
                                    "alpha": [0.001, 0.01, 0.1]})
        ],
    }


def plot_example(observed, target, pred_dict, path):
    # This function is used to plot out our estimate trajectory
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(observed[:, 0], observed[:, 1], "o-", label="Observed (3 s)", linewidth=2)
    ax.plot(target[:, 0], target[:, 1], "ko-", label="Actual next 1 s", linewidth=2)
    for name, positions in pred_dict.items():
        ax.plot(positions[:, 0], positions[:, 1], "o--", markersize=3, label=name)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title("Observed and Estimated Trajectories between Different Models")
    ax.invert_yaxis()
    ax.axis("equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_comparison(results, path):
    # Compare model performance across three evaluation metrics.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    metrics = ["ADE_px", "FDE_px", "RMSE_px"]

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(results["Model"], results[metric])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_ylabel("Error (pixels)")
        ax.set_title(metric.replace("_px", ""))
        ax.tick_params(axis="x", rotation=30)
        ax.margins(y=0.15)

    fig.suptitle("Experiment 1: Model Performance Comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)



def main():
    # Step 1: Load and prepare data.
    # Get path for input data and set path for output data
    code_dir = Path(__file__).resolve().parent
    csv_path = code_dir.parent / "Data" / "cleaned_pedestrian.csv"

    out_dir = code_dir / "experiment1_results"
    out_dir.mkdir(exist_ok=True)

    # Read in pre cleaned data, split the into three containers
    trajectories, metadata = load_trajectories(csv_path)
    splits = split_video_disjoint(metadata)

    X, y, origins, observed, target = make_features(
        trajectories, OBS_STEPS, PRED_STEPS, TARGET_START
    )

    train_indices = splits["train"]
    val_indices = splits["validation"]
    test_indices = splits["test"]

    # Print out the info
    # Print dataset information and save dataset splits.
    print("Loaded trajectories:", len(trajectories))
    print("X shape:", X.shape, "y shape:", y.shape)

    for name, indices in splits.items():
        metadata.loc[indices, "split"] = name

        print(f"{name}: {len(indices)} trajectories, "
              f"{metadata.iloc[indices]['group_video'].nunique()} videos")

    metadata.to_csv(out_dir / "split_manifest.csv", index=False)

    # Step 2: Evaluate baseline models
    # We use two baseline models to compare with our ML models
    baselines = {
        "Constant Position": constant_position,
        "Constant Velocity": constant_velocity
    }
    # Create dictionaries to save model information
    validation_scores = {}
    configurations = {}

    # Go through each baseline model
    for name, prediction_fn in baselines.items():
        val_pred = prediction_fn(observed[val_indices])
        val_metrics = regression_metrics(target[val_indices], val_pred)
        validation_scores[name] = val_metrics["ADE_px"]
        configurations[name] = "No training required"
        print(name, "validation:", val_metrics)

    # Step 3: Train machine learning models
    # Save the best trained model for each model type
    trained_models = {}

    # Go through each type of ML model
    for name, candidates in get_candidates().items():
        # Set the initial best ADE to infinity
        best_ade = float("inf")

        # Train each model with different parameters
        for label, candidate in candidates:
            candidate.fit(X[train_indices], y[train_indices])
            # Predict relative position
            val_relative_pred = candidate.predict(X[val_indices]).reshape(-1, PRED_STEPS, 2)

            # Convert relative positions back to absolute positions
            val_pred = val_relative_pred + origins[val_indices, None, :]

            # Calculate prediction error
            val_metrics = regression_metrics(target[val_indices], val_pred)
            val_ade = val_metrics["ADE_px"]

            print(f"{name}: {label}; validation ADE = {val_ade:.3f}")

            # Save the model if it performs better than the previous one
            if val_ade < best_ade:
                best_ade = val_ade
                trained_models[name] = candidate
                configurations[name] = label

        # Save the best ADE of each model type
        validation_scores[name] = best_ade

    # Step 4: Select the best model
    # Find the model with the lowest validation ADE
    best_model = min(validation_scores, key=validation_scores.get)

    print("\nBest model:", best_model)
    print("Validation ADE:", validation_scores[best_model])
    print("Configuration:", configurations[best_model])

    # Step 5: Evaluate all five models using the test set
    # Create containers to save the testing results
    results = []
    predictions = []
    example_pred = {}

    for name in validation_scores:
        if name in baselines:
            test_pred = baselines[name](observed[test_indices])
        else:
            test_rel_pred = trained_models[name].predict(X[test_indices]).reshape(-1, PRED_STEPS, 2)

            test_pred = test_rel_pred + origins[test_indices, None, :]
        # Calculate test errors
        test_metrics = regression_metrics(target[test_indices], test_pred)

        # Save model performance
        results.append({
            "Model": name,
            "Validation_ADE_px": validation_scores[name],
            **test_metrics,
            "Configuration": configurations[name],
            "Test_Tracks": len(test_indices),
            "Test_Videos": metadata.iloc[test_indices]["group_video"].nunique()
        })

        # Save all predictions and one example for plotting
        predictions.append((name, test_pred))
        example_pred[name] = test_pred[0]
        print(name, "\ntest:", test_metrics)

    # Convert the results to df
    results_df = pd.DataFrame(results).sort_values("ADE_px").reset_index(drop=True)
    results_df.to_csv(out_dir / "experiment1_metrics.csv", index=False)
    print(results_df[
              ["Model", "Validation_ADE_px", "ADE_px", "FDE_px", "RMSE_px"]
          ].round(3).to_string(index=False))

    # Plot the actual and predicted trajectories
    plot_example(observed[test_indices[0]],target[test_indices[0]],example_pred,out_dir / "trajectory_example.png")

    # Plot the comparison of ADE, FDE and RMSE
    plot_comparison(results_df,out_dir / "metric_comparison.png")
    # Save the experiment settings for future experiments
    summary = {
        "seed": SEED,
        "sample_fps": SAMPLE_FPS,
        "observation_steps": OBS_STEPS,
        "prediction_steps": PRED_STEPS,
        "prediction_start": TARGET_START,
        "best_model": best_model,
        "best_configuration": configurations[best_model],
        "validation_ade": validation_scores[best_model]
    }
    print(summary)

if __name__ == "__main__":
    main()
