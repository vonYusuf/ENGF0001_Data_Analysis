"""
Compute the "normal" statistics of the bioreactor from no-fault CSV logs.

Usage:
    python analyse_baseline.py                       # uses every data/nofaults_*.csv
    python analyse_baseline.py data/nofaults_X.csv   # uses specific file(s)

Prints a summary table and saves the numbers to baseline.json so the detector
can load them instead of hard-coding thresholds.
"""
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
BASELINE_PATH = PROJECT_DIR / "baseline.json"

# Features the detector is likely to use. Errors are measured relative to the
# setpoint so the same baseline works when setpoints change.
FEATURES = [
    "temp_error", "pH_error", "rpm_error",
    "temperature_C_spread", "pH_spread", "rpm_spread",
    "actuators_avg_heater_pwm", "actuators_avg_motor_pwm",
    "actuators_avg_acid_pwm", "actuators_avg_base_pwm",
    "dosing_l_acid", "dosing_l_base", "heater_energy_Wh",
]


def load(paths):
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="window_end").sort_values("window_end")

    df["temp_error"] = df["temperature_C_mean"] - df["setpoints_temperature_C"]
    df["pH_error"] = df["pH_mean"] - df["setpoints_pH"]
    df["rpm_error"] = df["rpm_mean"] - df["setpoints_rpm"]
    for name in ("temperature_C", "pH", "rpm"):
        df[f"{name}_spread"] = df[f"{name}_max"] - df[f"{name}_min"]
    return df


def main():
    if len(sys.argv) > 1:
        paths = [Path(p) for p in sys.argv[1:]]
    else:
        paths = sorted(DATA_DIR.glob("nofaults_*.csv"))
    if not paths:
        sys.exit("No CSV files found. Run subscribe.py on the nofaults stream first.")

    df = load(paths)
    minutes = (df["window_end"].iloc[-1] - df["window_end"].iloc[0]) / 60
    print(f"Loaded {len(df)} samples (~{minutes:.1f} min) from {len(paths)} file(s)\n")

    if df["fault_active"].astype(str).str.lower().eq("true").any():
        print("WARNING: some rows have fault labels set - this is not clean baseline data.\n")

    # Check whether dosing/energy are running totals (always increasing).
    for col in ("dosing_l_acid", "dosing_l_base", "heater_energy_Wh"):
        increasing = (df[col].diff().dropna() >= 0).mean()
        print(f"{col}: increases in {increasing:.0%} of steps"
              + ("  -> looks cumulative, use .diff() instead" if increasing > 0.95 else ""))
    print()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda x: f"{x:.5g}")

    feats = df[FEATURES]
    summary = feats.describe(percentiles=[0.005, 0.01, 0.5, 0.99, 0.995]).T
    print(summary)

    print("\nLag-1 autocorrelation (near 1 = slow drift, near 0 = random noise):")
    print(feats.apply(lambda s: s.autocorr(lag=1)).round(2).to_string())

    baseline = {
        col: {
            "mean": float(feats[col].mean()),
            "std": float(feats[col].std()),
            "p0.5": float(feats[col].quantile(0.005)),
            "p99.5": float(feats[col].quantile(0.995)),
            "min": float(feats[col].min()),
            "max": float(feats[col].max()),
        }
        for col in FEATURES
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2))
    print(f"\nSaved baseline statistics to {BASELINE_PATH.name}")


if __name__ == "__main__":
    main()
