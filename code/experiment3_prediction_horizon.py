"""CS9548 Experiment 3: How far ahead is prediction reliable?

Run after Experiment 2: python experiment3_prediction_horizon.py
Uses E2-selected observation length and E1-selected Random Forest.
All conditions share the same video split and future start at sample 25.
Thresholds are illustrative pixel tolerances, NOT road-safety guarantees.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiment1_model_comparison import load_trajectories, split_video_disjoint
from experiment2_observation_length import (
    SAMPLE_FPS, RF_PARAMS, project_file, output_dir, train_evaluate,
)

HORIZON_STEPS = [1, 2, 3, 4, 5]    # 0.2 to 1.0 seconds, at 5 Hz.
# Pre-declared illustrative ADE tolerances in image pixels. Change BEFORE running.
ADE_THRESHOLDS_PX = {"Strict": 10.0, "Moderate": 15.0, "Relaxed": 20.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--e2-config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    csv_path = args.csv if args.csv else project_file("cleaned_pedestrian.csv")
    e2_config_path = (args.e2_config if args.e2_config else
                      output_dir("experiment2") / "experiment2_config.json")
    if not e2_config_path.exists():
        raise FileNotFoundError("Run Experiment 2 first. Missing " + str(e2_config_path))
    e2_config = json.loads(e2_config_path.read_text(encoding="utf-8"))
    obs_steps = int(e2_config["selected_observation_steps"])
    # Prevent accidentally combining E2 and E3 from different source files.
    if csv_path.resolve() != Path(e2_config["csv"]).resolve():
        raise ValueError("Experiment 3 CSV must match Experiment 2 CSV. "
                         "Rerun E2 with this CSV before E3.")
    out = args.out if args.out else output_dir("experiment3")
    out.mkdir(parents=True, exist_ok=True)

    tracks, meta, skipped = load_trajectories(csv_path)
    split = split_video_disjoint(meta)
    print(f"Experiment 3: {obs_steps / SAMPLE_FPS:g}s history; "
          f"{len(tracks)} tracks; skipped={skipped}")
    records = []
    for steps in HORIZON_STEPS:
        scores = train_evaluate(tracks, split, obs_steps, steps)
        record = {"Observation_s": obs_steps / SAMPLE_FPS,
                  "Prediction_s": steps / SAMPLE_FPS,
                  "Prediction_steps": steps,
                  "Validation_ADE_px": scores["validation"]["ADE_px"],
                  "Validation_FDE_px": scores["validation"]["FDE_px"],
                  "Validation_RMSE_px": scores["validation"]["RMSE_px"],
                  "Test_ADE_px": scores["test"]["ADE_px"],
                  "Test_FDE_px": scores["test"]["FDE_px"],
                  "Test_RMSE_px": scores["test"]["RMSE_px"],
                  "Test_Tracks": len(split["test"])}
        records.append(record)
        print(f"Horizon {steps / SAMPLE_FPS:g}s: validation ADE="
              f"{record['Validation_ADE_px']:.2f} px, "
              f"test ADE={record['Test_ADE_px']:.2f} px")
    results = pd.DataFrame(records)
    results.to_csv(out / "experiment3_metrics.csv", index=False)

    summary = []
    for level, threshold in ADE_THRESHOLDS_PX.items():
        # A reliable horizon must be valid at ALL shorter evaluated horizons.
        # This guards against nonmonotonic noise across independently fitted RFs.
        valid_up_to = 0.0
        for _, row in results.sort_values("Prediction_steps").iterrows():
            if row.Validation_ADE_px <= threshold:
                valid_up_to = float(row.Prediction_s)
            else:
                break
        summary.append({"Tolerance": level, "ADE_limit_px": threshold,
                        "Reliable_horizon_s": valid_up_to,
                        "Selection_dataset": "validation"})
    reliability = pd.DataFrame(summary)
    reliability.to_csv(out / "experiment3_reliable_horizons.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(results.Prediction_s, results.Validation_ADE_px, "o-", label="Validation ADE")
    ax.plot(results.Prediction_s, results.Test_ADE_px, "s--", label="Test ADE (report only)")
    for level, threshold in ADE_THRESHOLDS_PX.items():
        ax.axhline(threshold, linestyle=":", label=f"{level}: {threshold:g} px")
    ax.set(xlabel="Prediction horizon (seconds)", ylabel="ADE (pixels)",
           title="Experiment 3: reliable prediction horizon")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "experiment3_ade.png", dpi=200)
    plt.close(fig)

    config = {
        "experiment": 3, "model": "Random Forest", "rf_params": RF_PARAMS,
        "observation_s": obs_steps / SAMPLE_FPS,
        "prediction_s": [s / SAMPLE_FPS for s in HORIZON_STEPS],
        "ade_tolerances_px": ADE_THRESHOLDS_PX,
        "selection": "Longest contiguous-from-0 horizon with validation ADE under threshold",
        "note": "Thresholds are illustrative image-pixel criteria, not safety standards.",
        "source_e2_config": str(e2_config_path.resolve()),
        "source_csv": str(csv_path.resolve()),
        "n_trajectories": len(tracks),
    }
    (out / "experiment3_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nReliable horizons from VALIDATION:")
    print(reliability.to_string(index=False))
    print("Files saved to:", out.resolve())


if __name__ == "__main__":
    main()
