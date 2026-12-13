"""
Windowed residual anomaly detector for the ENGF0001 bioreactor simulator.

Pipeline for every 1-second message (follows the lecture slides):
  1. Residuals  - how far each signal is from what "normal" predicts:
                  * sensor errors vs setpoint (catch a fault starting or clearing),
                  * actuator effort vs its usual level (the controller hides sensor
                    faults, but not the effort it takes to do so),
                  * a heat-balance model: does the temperature change the way the
                    heater duty says it should? (slide "Models with inputs")
     Sensor latches: a biased sensor appears as a sudden step in its reading when
                  the bias starts and an opposite step when it ends. The detector
                  remembers the first step and stays alarmed until the second, even
                  though the controller hides the bias in between.
  2. Smoothing  - rolling mean of each residual over a short window.
  3. z-scores   - robust: (value - median) / (1.4826 * MAD), learnt once on nofaults.
  4. Score      - max over features of |z| / feature threshold (1.0 = threshold).
  5. Decision   - windowed k-of-N rule with hysteresis to stop the alarm flickering.
  6. Scoring    - per-sample TP/TN/FP/FN and per-fault-event detection, when the
                  stream carries labels. Labels are never used to make a decision.

Usage:
    python detector.py train                              # learn from the recordings in data/
    python detector.py replay data/single_fault_X.csv     # test offline on a recording (-v: every line)
    python detector.py replay --save                      # all recordings, results written to results/
    python detector.py live single_fault                  # run live; results saved to results/live_...
    python detector.py live <stream> --no-score           # live demo: detections only, no TP/FP
                                                          #   (-v: one line per message instead)

Saved results (CSV, open in Excel or pandas):
    summary.csv      one row per stream: TP, TN, FP, FN, precision, recall, F1,
                     false-alarm rate, faults caught, mean/max detection delay
    faults.csv       one row per labelled fault: type, start, duration, delay,
                     fraction of it alarmed, what the detector named it
    fault_types.csv  recall for each fault type
    alarms.csv       one row per alarm the detector raised (also without labels)
    messages.csv     (live runs only) every message received, in subscribe.py's format
"""
import contextlib
import csv
import glob
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
PARAMS_PATH = PROJECT_DIR / "detector_params.json"

# ---------------------------------------------------------------------------
# Settings (tuned on the labelled single_fault and three_faults recordings)
# ---------------------------------------------------------------------------
# Feature name -> smoothing window in samples. Raw residuals come from raw_features().
FEATURES = {
    "temp_error": 3,     # temperature reading - setpoint
    "pH_error": 5,       # pH reading - setpoint
    "rpm_error": 3,      # stirring speed - setpoint
    "heater_pwm": 10,    # heater effort (vs its learnt normal level)
    "pH_pumps": 10,      # acid duty - base duty (vs its learnt normal level)
    "motor_pwm": 10,     # stirrer effort (vs its learnt normal level)
    "heat_balance": 10,  # actual temperature change - change predicted from heater duty
}
# Features measured against a learnt level rather than a setpoint. Their normal level
# depends on the setpoints, so it is re-learnt after a setpoint change.
LEVEL_FEATURES = ("heater_pwm", "pH_pumps", "motor_pwm")

FEATURE_QUANTILE = 0.999   # 99.9% of normal |z| values lie below a feature's threshold...
THRESHOLD_MARGIN = 2.0     # ...and the threshold is this many times that value
# Extra margin per feature. heat_balance also reacts (correctly but unhelpfully for the
# labels) to the reactor recovering after a fault, so it gets a wider band.
FEATURE_MARGIN = {"heat_balance": 2.0}
STARTUP_CAUTION_S = 90     # at most this long in cautious start-up mode (see Detector)
WINDOW_N = 6               # look at the last N samples...
ALARM_K = 2                # ...raise the alarm if at least K of them are above threshold
CLEAR_K = 1                # ...clear it once at most CLEAR_K of them are above threshold
SETTLE_S = 180             # after a setpoint change: ignore this many seconds of transient
RELEARN_S = 60             # ...and re-learn actuator levels from the last RELEARN_S of it
# Setpoints of the nofaults training data (temperature degC, pH, rpm). If the detector is
# started while the stream runs at other setpoints (variable_setpoints changes them every
# hour), the actuator levels it learnt do not apply, so it re-learns them first.
DEFAULT_TRAINING_SETPOINTS = (30.0, 5.0, 1000.0)

# Features that vote in the alarm decision. temp_error and heater_pwm are still computed
# (they help name the fault) but do not vote: they stay abnormal for ~10 minutes while the
# reactor recovers after a fault has cleared, which the labels count as false positives.
DECISION_FEATURES = ("heat_balance", "pH_error", "pH_pumps", "rpm_error", "motor_pwm")

# Sensor-offset latches. A biased sensor shows up as a sudden step in its reading when the
# bias appears, and an equal and opposite step when it disappears; in between, the
# controller hides it. Healthy readings never step this far (largest seen: 0.09 degC/s,
# and pH never more than 0.9 from its setpoint).
TEMP_STEP_C = 1.0          # temperature change over 2 s that counts as a sensor step
PH_STEP = 2.0              # pH this far from setpoint counts as a sensor step
# A pH bias APPEARING is sudden: within one message the lowest reading (pH_min) falls at
# least this far below the previous mean (all 47 of 48 recorded onsets fell >= 3.08).
# The slow undershoot after a bias clears (pH sinks ~2.5 below setpoint over 15-30 s)
# never does, and the fast fall from the clearing spike (pH ~10) starts far above the
# setpoint, so neither re-opens the latch.
PH_SUDDEN_DROP = 2.5
PH_FLOOR = 0.1             # pH reading at/below this is stuck at the sensor's lower limit
# Direction in which a sensor reading steps when a bias APPEARS (-1 = down, +1 = up,
# None = either). In every recording so far, all 8 temperature-bias and 7 pH-bias faults
# started with the reading stepping down and ended with it stepping up. Knowing this
# lets the detector tell "bias appearing" from "bias disappearing", e.g. when it is
# started part-way through a fault. Set to None if a stream behaves differently.
TEMP_BIAS_STEP = -1
PH_BIAS_STEP = -1
LATCH_MAX_S = 300        # give up on a latch if no opposite step is seen in this time
QUIET_AFTER_STEP_S = 12    # after a sensor step, that loop's features don't vote for this long

HEAT_LAG = 10              # heat model uses the mean heater duty over the previous HEAT_LAG s
HEAT_KEEP = 0.7            # robust fit: refit on the best-fitting 70% of samples
MAX_GAP_S = 3              # a jump in window_end bigger than this restarts the history

SUSPECTS = {
    "temp_error": "temperature", "heater_pwm": "temperature", "heat_balance": "temperature",
    "pH_error": "pH", "pH_pumps": "pH",
    "rpm_error": "stirring", "motor_pwm": "stirring",
}


# ---------------------------------------------------------------------------
# Message parsing (same column names as subscribe.py writes)
# ---------------------------------------------------------------------------
def flatten(d, prefix=""):
    flat = {}
    for key, value in d.items():
        name = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten(value, name))
        else:
            flat[name] = value
    return flat


def row_from_message(data):
    """Turn one JSON message into a flat row. Fault labels kept separately, never as inputs."""
    data = dict(data)
    faults = data.pop("faults", None)
    row = flatten(data)
    if isinstance(faults, dict) and "last_active" in faults:
        active = faults.get("last_active") or []
        row["fault_active"] = len(active) > 0
        row["fault_names"] = ";".join(
            f.get("name", str(f)) if isinstance(f, dict) else str(f) for f in active)
    else:
        row["fault_active"] = None      # unlabelled stream (e.g. the live demo)
        row["fault_names"] = ""
    return row


def rows_from_csv(path):
    """Read a CSV written by subscribe.py, converting numbers and labels back."""
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            row = {}
            for key, value in raw.items():
                if key == "fault_names":
                    row[key] = value or ""
                elif key == "fault_active":
                    row[key] = {"True": True, "False": False}.get(value)
                else:
                    try:
                        row[key] = float(value)
                    except (TypeError, ValueError):
                        row[key] = None
            yield row


def load_rows(paths):
    rows = []
    for p in paths:
        file_rows = list(rows_from_csv(p))
        if file_rows:
            file_rows[0]["_new_file"] = True     # never treat two files as continuous
        rows.extend(file_rows)
    return rows


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _diff(row, a, b):
    try:
        return row[a] - row[b]
    except (KeyError, TypeError):
        return None


class FeatureExtractor:
    """Turns each row into smoothed residuals. Keeps the short history it needs."""

    def __init__(self, heat_model=None):
        self.heat_model = heat_model          # (c, a, b) or None
        self.buffers = {name: deque(maxlen=win) for name, win in FEATURES.items()}
        self.heater_hist = deque(maxlen=HEAT_LAG)
        self.prev = None

    def reset(self):
        for buf in self.buffers.values():
            buf.clear()
        self.heater_hist.clear()
        self.prev = None

    def raw_features(self, row):
        """Unsmoothed residuals for this row (None where data is missing)."""
        if row.get("_new_file") or (
                self.prev is not None and row.get("window_end") is not None
                and self.prev.get("window_end") is not None
                and row["window_end"] - self.prev["window_end"] > MAX_GAP_S):
            self.reset()

        raw = {
            "temp_error": _diff(row, "temperature_C_mean", "setpoints_temperature_C"),
            "pH_error": _diff(row, "pH_mean", "setpoints_pH"),
            "rpm_error": _diff(row, "rpm_mean", "setpoints_rpm"),
            "heater_pwm": row.get("actuators_avg_heater_pwm"),
            "pH_pumps": _diff(row, "actuators_avg_acid_pwm", "actuators_avg_base_pwm"),
            "motor_pwm": row.get("actuators_avg_motor_pwm"),
            "heat_balance": None,
        }
        heat_inputs = self.heat_inputs(row)
        if heat_inputs is not None and self.heat_model is not None:
            d_temp, heater, temp_prev = heat_inputs
            c, a, b = self.heat_model
            raw["heat_balance"] = d_temp - (c + a * heater + b * temp_prev)

        if row.get("actuators_avg_heater_pwm") is not None:
            self.heater_hist.append(row["actuators_avg_heater_pwm"])
        self.prev = row
        return raw

    def heat_inputs(self, row):
        """(temperature change this step, mean heater duty before it, previous temperature)."""
        if (self.prev is None or len(self.heater_hist) < HEAT_LAG
                or row.get("temperature_C_mean") is None
                or self.prev.get("temperature_C_mean") is None):
            return None
        return (row["temperature_C_mean"] - self.prev["temperature_C_mean"],
                sum(self.heater_hist) / len(self.heater_hist),
                self.prev["temperature_C_mean"])

    def update(self, row, sensor_step=False):
        """Return {feature: smoothed residual or None}.

        sensor_step: the temperature reading jumped this sample because of a sensor
        step, not physics, so leave this sample out of the heat-balance residual.
        """
        out = {}
        raw = self.raw_features(row)
        if sensor_step:
            raw["heat_balance"] = None
        for name, value in raw.items():
            if value is not None and not math.isnan(value):
                self.buffers[name].append(value)
            buf = self.buffers[name]
            # Only report once the window is full: a partly-filled average is noisier
            # than the thresholds (learnt on full windows) allow for.
            out[name] = sum(buf) / len(buf) if len(buf) == buf.maxlen else None
        return out


def quantile(values, q):
    s = sorted(values)
    if not s:
        return float("nan")
    pos = q * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def median(values):
    return quantile(values, 0.5)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def fit_heat_model(rows):
    """Fit  dT = c + a * heater + b * T_prev  by trimmed least squares.

    The nofaults stream barely moves, so it cannot show how temperature responds to
    the heater. Any recording that contains bigger swings can, and fault labels are
    NOT needed: the trimmed fit repeatedly drops the 30% of samples that fit worst,
    which removes fault periods automatically.
    """
    import numpy as np

    extractor = FeatureExtractor()
    samples = []
    for row in rows:
        inputs = extractor.heat_inputs(row) if not row.get("_new_file") else None
        extractor.raw_features(row)          # advances history (and resets on gaps)
        if inputs is not None:
            samples.append(inputs)
    if len(samples) < 100:
        sys.exit("Not enough data to fit the heat model.")
    y = np.array([s[0] for s in samples])
    x = np.array([[1.0, s[1], s[2]] for s in samples])
    keep = np.ones(len(y), dtype=bool)
    for _ in range(20):
        coef, *_ = np.linalg.lstsq(x[keep], y[keep], rcond=None)
        resid = np.abs(y - x @ coef)
        keep = resid <= np.quantile(resid, HEAT_KEEP)
    return [float(v) for v in coef], len(samples)


def train(baseline_paths, model_paths):
    # 1. Heat-balance model from every recording, labels ignored.
    model_rows = load_rows(model_paths)
    heat_model, n_model = fit_heat_model(model_rows)
    c, a, b = heat_model
    print(f"Heat model (from {n_model} samples, {len(model_paths)} files, labels unused):")
    print(f"  dT = {c:+.4f} {a:+.4f}*heater {b:+.5f}*T_prev")

    # 2. Centre, spread and threshold of every feature from fault-free data only.
    rows = load_rows(baseline_paths)
    if any(r.get("fault_active") for r in rows):
        print("WARNING: some baseline rows carry fault labels.")
    extractor = FeatureExtractor(heat_model)
    series = {name: [] for name in FEATURES}
    for row in rows:
        for name, value in extractor.update(row).items():
            if value is not None:
                series[name].append(value)

    setpoints = [(r.get("setpoints_temperature_C"), r.get("setpoints_pH"), r.get("setpoints_rpm"))
                 for r in rows]
    params = {"heat_model": heat_model, "features": {}, "samples": len(rows),
              "training_setpoints": max(set(setpoints), key=setpoints.count),
              "baseline_files": [Path(p).name for p in baseline_paths],
              "model_files": [Path(p).name for p in model_paths]}
    print(f"\nBaseline from {len(rows)} fault-free samples:")
    for name, values in series.items():
        centre = median(values)
        sigma = 1.4826 * median([abs(v - centre) for v in values])
        # Guard against a near-zero MAD (e.g. pumps that are usually off).
        std = math.sqrt(sum((v - centre) ** 2 for v in values) / max(len(values) - 1, 1))
        sigma = max(sigma, 0.25 * std, 1e-9)
        threshold = THRESHOLD_MARGIN * FEATURE_MARGIN.get(name, 1.0) * quantile(
            [abs(v - centre) / sigma for v in values], FEATURE_QUANTILE)
        params["features"][name] = {"median": centre, "sigma": sigma, "threshold": threshold}
        print(f"  {name:12s} median={centre:+.5f}  sigma={sigma:.5f}  threshold |z|={threshold:.2f}")

    PARAMS_PATH.write_text(json.dumps(params, indent=2))
    print(f"\nSaved {PARAMS_PATH.name}")


# ---------------------------------------------------------------------------
# The detector
# ---------------------------------------------------------------------------
class Latch:
    """Remembers a sensor step until the opposite step (or a timeout) clears it."""

    CONTINUATION_S = 4      # a step spread over several messages is still one step

    def __init__(self, opening_direction=None):
        self.opening_direction = opening_direction   # only steps this way open the latch
        self.sign = 0           # 0 = not latched, -1 / +1 = direction of the opening step
        self.age = 0
        self.last_step_sign = 0
        self.since_step = 0

    def update(self, step, blip_back=False, can_open=True):
        """step: signed size of a step this sample (0 if none). Returns True while latched.

        can_open=False: a step now cannot start a latch (it can still end one).
        """
        self.since_step += 1
        direction = (1 if step > 0 else -1) if step else 0
        # Ignore the rest of a step we have already acted on.
        if direction and direction == self.last_step_sign and self.since_step <= self.CONTINUATION_S:
            direction = 0
        if self.sign == 0:
            if direction and can_open and self.opening_direction in (None, direction):
                self.sign, self.age = direction, 0
        else:
            self.age += 1
            if (direction and direction != self.sign) or self.age > LATCH_MAX_S \
                    or (blip_back and self.age == 1):
                self.sign = 0
        if direction:
            self.last_step_sign, self.since_step = direction, 0
        return self.sign != 0

    def reset(self):
        self.sign = 0
        self.last_step_sign = 0


class Detector:
    def __init__(self, params, features=None):
        self.feat = {k: dict(v) for k, v in params["features"].items()}
        self.active = list(features or DECISION_FEATURES)
        self.extractor = FeatureExtractor(params.get("heat_model"))
        self.recent = deque(maxlen=WINDOW_N)      # True/False: sample above threshold?
        self.alarm = False
        self.setpoints = None
        self.trained_setpoints = tuple(params.get("training_setpoints",
                                                  DEFAULT_TRAINING_SETPOINTS))
        self.settle_left = 0
        self.settle_reason = None     # "changed" or "new" while settling, for the display
        self.relearn = {name: deque(maxlen=RELEARN_S) for name in LEVEL_FEATURES}
        self.temps = deque(maxlen=3)              # last 3 temperature readings
        self.prev_ph = None                       # previous pH mean (for sudden drops)
        self.temp_latch, self.ph_latch = Latch(TEMP_BIAS_STEP), Latch(PH_BIAS_STEP)
        # Seconds left during which a loop's features may not vote, because a sensor
        # step that the latch has already explained is still passing through them.
        self.quiet = {"temperature": 0, "pH": 0}
        # True from start-up until we know the reactor's history (see _update_latches).
        self.joined_mid_disturbance = True
        self.samples_seen = 0

    def _check_setpoints(self, row):
        sp = (row.get("setpoints_temperature_C"), row.get("setpoints_pH"),
              row.get("setpoints_rpm"))
        if self.setpoints is not None and sp != self.setpoints:
            # Legitimate change: let the controller settle, then re-learn actuator levels.
            self._start_relearn(SETTLE_S, "changed")
        elif self.setpoints is None and None not in sp and sp != self.trained_setpoints:
            # Started while the stream already runs at other setpoints than the training
            # data: the reactor is not moving to them now, so no settling is needed, but
            # the usual motor/heater/pump levels must be re-learnt before they can vote.
            self._start_relearn(RELEARN_S, "new")
        self.setpoints = sp

    def _start_relearn(self, seconds, reason):
        self.settle_left = seconds
        self.settle_reason = reason
        for buf in self.relearn.values():
            buf.clear()
        self.recent.clear()
        self.alarm = False
        self.temp_latch.reset()
        self.ph_latch.reset()

    def _update_latches(self, row):
        """Track sudden sensor steps.

        Returns (temperature latched, pH latched, temperature step seen this sample).
        """
        temp = row.get("temperature_C_mean")
        temp_step = 0
        if temp is not None:
            self.temps.append(temp)
            change = self.temps[-1] - self.temps[0]       # change over the last 2 s
            last = self.temps[-1] - self.temps[-2] if len(self.temps) > 1 else 0
            if abs(change) > TEMP_STEP_C and abs(last) > TEMP_STEP_C / 2:
                temp_step = change
        # Without a known opening direction, a step seen just after start-up may be a
        # bias disappearing; don't let it open the latch while the history is unknown.
        can_open = TEMP_BIAS_STEP is not None or not self.joined_mid_disturbance
        temp_latched = self.temp_latch.update(temp_step, can_open=can_open)
        if temp_step:
            self.joined_mid_disturbance = False

        ph_err = _diff(row, "pH_mean", "setpoints_pH")
        ph_step = 0
        if ph_err is not None:
            sp, prev = row["setpoints_pH"], self.prev_ph
            ph_min = row.get("pH_min")
            ph_max = row.get("pH_max")
            ph_min = row["pH_mean"] if ph_min is None else ph_min
            ph_max = row["pH_mean"] if ph_max is None else ph_max
            # At low setpoints (pH 3-3.5) a biased reading is stuck at the sensor's floor
            # (0.00), so the controller cannot hide it and it never overshoots when the
            # bias clears: it just jumps back up to near the setpoint. Only a jump up
            # from the floor counts; at higher setpoints the controller pulls a crashed
            # reading back up within ~2 s, and that rise must not end the latch.
            from_floor = prev is not None and prev <= PH_FLOOR \
                and ph_max - prev >= PH_SUDDEN_DROP
            if ph_err > PH_STEP or from_floor:
                ph_step = max(ph_err, ph_max - prev if from_floor else 0)   # bias clearing
            elif (prev is not None and prev - sp < PH_STEP / 2      # started from normal
                    and sp - ph_min > PH_STEP                        # ends far too low
                    and prev - ph_min >= PH_SUDDEN_DROP):            # within one message
                ph_step = -(sp - ph_min)          # sudden crash: bias appearing
        self.prev_ph = row.get("pH_mean")
        if ph_err is None:
            ph_latched = self.ph_latch.sign != 0
        else:
            # A reading that is back to normal one sample after the step was a 1 s blip.
            ph_latched = self.ph_latch.update(ph_step, blip_back=abs(ph_err) < 1.0)

        for loop, step in (("temperature", temp_step), ("pH", ph_step)):
            if step:
                self.quiet[loop] = QUIET_AFTER_STEP_S
            elif self.quiet[loop] > 0:
                self.quiet[loop] -= 1
        return temp_latched, ph_latched, bool(temp_step)

    def update(self, row):
        """Process one sample. Returns a dict describing the decision."""
        self._check_setpoints(row)
        self.samples_seen += 1
        if self.samples_seen > STARTUP_CAUTION_S:
            self.joined_mid_disturbance = False
        if self.settle_left > 0:
            self.temps.clear()
            temp_latched = ph_latched = temp_step = False
        else:
            temp_latched, ph_latched, temp_step = self._update_latches(row)
        values = self.extractor.update(row, sensor_step=temp_step)

        if self.settle_left > 0:
            self.settle_left -= 1
            for name in LEVEL_FEATURES:
                if values.get(name) is not None:
                    self.relearn[name].append(values[name])
            if self.settle_left == 0:
                for name, buf in self.relearn.items():
                    if buf:
                        self.feat[name]["median"] = median(buf)
            return self._result(row, {}, 0.0, None, settling=True)

        z, ratio = {}, {}
        for name, value in values.items():
            if value is None or name not in self.feat:
                continue
            f = self.feat[name]
            z[name] = (value - f["median"]) / f["sigma"]
            # Until we know the reactor's history (started mid-disturbance), also let the
            # direct temperature checks vote: better to flag an unexplained disturbance
            # than to miss a fault that was already under way when we started.
            votes = name in self.active or (self.joined_mid_disturbance
                                            and name in ("temp_error", "heater_pwm"))
            if votes and not self.quiet.get(SUSPECTS[name]):
                ratio[name] = abs(z[name]) / f["threshold"]
        score = max(ratio.values()) if ratio else 0.0
        top = max(ratio, key=ratio.get) if ratio else None
        if self.joined_mid_disturbance and "heater_pwm" in z \
                and abs(z["heater_pwm"]) < self.feat["heater_pwm"]["threshold"]:
            self.joined_mid_disturbance = False

        self.recent.append(score >= 1.0 or temp_latched or ph_latched)
        hits = sum(self.recent)
        if not self.alarm and hits >= ALARM_K:
            self.alarm = True
        elif self.alarm and hits <= CLEAR_K:
            self.alarm = False

        suspects = []
        if self.alarm:
            if temp_latched:
                suspects.append("therm_voltage_bias")
            if ph_latched:
                suspects.append("ph_offset_bias")
            if top and ratio[top] >= 1.0 and not suspects:
                suspects.append(self._name_from_feature(z, top))
        return self._result(row, z, score, ";".join(suspects) or None,
                            latched={"temperature": temp_latched, "pH": ph_latched})

    def _result(self, row, z, score, suspect, settling=False, latched=None):
        return {
            "time": row.get("window_end"),
            "anomalous": self.alarm,
            "score": round(score, 3),
            "suspect": suspect if self.alarm else None,
            "settling": settling,
            "settling_reason": self.settle_reason if settling else None,
            "latched": latched or {"temperature": False, "pH": False},
            "z": {k: round(v, 2) for k, v in z.items()},
        }

    @staticmethod
    def _name_from_feature(z, top):
        """Best guess at the fault when no sensor step was seen (optional task 6)."""
        loop = SUSPECTS[top]
        if loop == "temperature":
            # No sensor step, but the temperature is not following the heater duty, and
            # the heater is working harder than usual: the heater is weak.
            if z.get("heat_balance", 0) < 0 and z.get("heater_pwm", 0) > 0:
                return "heater_power_loss"
            return "temperature loop"
        if loop == "pH":
            return "ph_offset_bias"
        return f"{loop} loop"



# ---------------------------------------------------------------------------
# Scoring against labels, and a log of what the detector reported
# ---------------------------------------------------------------------------
def _ratio(num, den):
    return num / den if den else None


class Scorer:
    """Keeps score for one stream.

    * Per sample: TP / TN / FP / FN, precision, recall, F1, false-alarm rate.
    * Per fault event (one continuous labelled fault period): when it started, how
      long it lasted, whether and how quickly it was detected, how much was alarmed.
    * Per fault type: recall for each fault name, so the three faults can be compared.
    * Per alarm (one continuous alarm period): kept even without labels, so a live
      demo on an unlabelled stream still produces a log of what was detected.
    """

    def __init__(self):
        self.tp = self.tn = self.fp = self.fn = 0
        self.events = []          # labelled fault periods
        self.alarms = []          # periods during which the detector alarmed
        self.by_type = {}         # fault name -> {"samples": n, "alarmed": n}
        self._event = None
        self._alarm = None

    def update(self, predicted, actual, t=None, names="", suspect=None):
        # Alarm log (works with or without labels).
        if predicted:
            if self._alarm is None:
                self._alarm = {"start": t, "end": t, "samples": 0, "suspects": [],
                               "overlaps_fault": False}
                self.alarms.append(self._alarm)
            self._alarm["end"] = t
            self._alarm["samples"] += 1
            for s in filter(None, (suspect or "").split(";")):
                if s not in self._alarm["suspects"]:
                    self._alarm["suspects"].append(s)
            if actual:
                self._alarm["overlaps_fault"] = True
        else:
            self._alarm = None

        if actual is None:
            return
        if predicted and actual:
            self.tp += 1
        elif predicted and not actual:
            self.fp += 1
        elif not predicted and actual:
            self.fn += 1
        else:
            self.tn += 1

        if actual:
            for name in filter(None, names.split(";")):
                counts = self.by_type.setdefault(name, {"samples": 0, "alarmed": 0})
                counts["samples"] += 1
                counts["alarmed"] += bool(predicted)
            if self._event is None:
                self._event = {"start": t, "end": t, "samples": 0, "alarmed": 0,
                               "faults": [], "detected_at": None, "named_as": []}
                self.events.append(self._event)
            e = self._event
            e["end"] = t
            e["samples"] += 1
            e["alarmed"] += bool(predicted)
            for name in filter(None, names.split(";")):
                if name not in e["faults"]:
                    e["faults"].append(name)
            if predicted and e["detected_at"] is None:
                e["detected_at"] = t
            if predicted:
                for s in filter(None, (suspect or "").split(";")):
                    if s not in e["named_as"]:
                        e["named_as"].append(s)
        else:
            self._event = None

    def metrics(self):
        """Summary numbers. Ratios are None where they are undefined (e.g. no faults)."""
        p = _ratio(self.tp, self.tp + self.fp)
        r = _ratio(self.tp, self.tp + self.fn)
        f1 = 2 * p * r / (p + r) if p is not None and r is not None and p + r else None
        caught = [e for e in self.events if e["detected_at"] is not None]
        delays = [e["detected_at"] - e["start"] for e in caught]
        return {"samples": self.tp + self.tn + self.fp + self.fn,
                "tp": self.tp, "tn": self.tn, "fp": self.fp, "fn": self.fn,
                "precision": p, "recall": r, "f1": f1,
                "false_alarm_rate": _ratio(self.fp, self.fp + self.tn),
                "faults": len(self.events), "faults_caught": len(caught),
                "mean_delay_s": sum(delays) / len(delays) if delays else None,
                "max_delay_s": max(delays) if delays else None,
                "alarms": len(self.alarms),
                "false_alarms": sum(1 for a in self.alarms if not a["overlaps_fault"])}

    def fault_rows(self, t0=None):
        rows = []
        for i, e in enumerate(self.events, 1):
            delay = e["detected_at"] - e["start"] if e["detected_at"] is not None else None
            rows.append({
                "fault_no": i,
                "start_s": e["start"] - t0 if t0 is not None else e["start"],
                "duration_s": e["end"] - e["start"] + 1,
                "faults": ";".join(e["faults"]),
                "detected": e["detected_at"] is not None,
                "delay_s": delay,
                "samples": e["samples"],
                "alarmed_samples": e["alarmed"],
                "alarmed_fraction": round(e["alarmed"] / e["samples"], 3),
                "named_as": ";".join(e["named_as"]),
            })
        return rows

    def type_rows(self):
        return [{"fault_type": name, "samples": c["samples"], "alarmed_samples": c["alarmed"],
                 "recall": round(c["alarmed"] / c["samples"], 3)}
                for name, c in sorted(self.by_type.items())]

    def alarm_rows(self, t0=None):
        return [{"alarm_no": i,
                 "start_s": a["start"] - t0 if t0 is not None else a["start"],
                 "duration_s": a["end"] - a["start"] + 1,
                 "suspects": ";".join(a["suspects"]),
                 "during_labelled_fault": a["overlaps_fault"]}
                for i, a in enumerate(self.alarms, 1)]

    def summary(self):
        m = self.metrics()
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        delay = "-" if m["mean_delay_s"] is None else f"{m['mean_delay_s']:.1f}s"
        return (f"TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}  "
                f"precision={fmt(m['precision'])} recall={fmt(m['recall'])} F1={fmt(m['f1'])}  "
                f"faults caught={m['faults_caught']}/{m['faults']} (mean delay {delay})")


def write_csv(path, rows, fields=None):
    path.parent.mkdir(exist_ok=True)
    fields = fields or (list(rows[0]) if rows else ["(none)"])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else round(v, 4) if isinstance(v, float) else v)
                             for k, v in row.items()})


def save_results(out_dir, scorers, starts):
    """Write summary.csv, faults.csv, fault_types.csv and alarms.csv into out_dir."""
    summary, faults, types, alarms = [], [], [], []
    for name, scorer in scorers.items():
        summary.append({"stream": name, **scorer.metrics()})
        faults += [{"stream": name, **r} for r in scorer.fault_rows(starts.get(name))]
        types += [{"stream": name, **r} for r in scorer.type_rows()]
        alarms += [{"stream": name, **r} for r in scorer.alarm_rows(starts.get(name))]
    write_csv(out_dir / "summary.csv", summary)
    write_csv(out_dir / "faults.csv", faults,
              ["stream", "fault_no", "start_s", "duration_s", "faults", "detected", "delay_s",
               "samples", "alarmed_samples", "alarmed_fraction", "named_as"])
    write_csv(out_dir / "fault_types.csv", types,
              ["stream", "fault_type", "samples", "alarmed_samples", "recall"])
    write_csv(out_dir / "alarms.csv", alarms,
              ["stream", "alarm_no", "start_s", "duration_s", "suspects", "during_labelled_fault"])
    print(f"Saved summary.csv, faults.csv, fault_types.csv, alarms.csv to {out_dir}")


def load_detector(features=None):
    if not PARAMS_PATH.exists():
        sys.exit("No detector_params.json - run: python detector.py train")
    return Detector(json.loads(PARAMS_PATH.read_text()), features)


def format_line(result, row):
    label = {True: "FAULT", False: "ok", None: "?"}[row.get("fault_active")]
    flag = "ANOMALY" if result["anomalous"] else ("settling" if result["settling"] else "normal")
    extra = f"  suspect={result['suspect']}" if result["suspect"] else ""
    truth = f"  label={label}" + (f" ({row['fault_names']})" if row.get("fault_names") else "")
    return f"t={result['time']:.0f}  {flag:8s} score={result['score']:7.2f}{extra}{truth}"


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def replay(paths, verbose=False, features=None, save_dir=None):
    scorers, starts, results = {}, {}, {}
    for path in paths:
        detector, scorer = load_detector(features), Scorer()
        name = Path(path).name
        for row in load_rows([path]):
            starts.setdefault(name, row.get("window_end"))
            result = detector.update(row)
            if not result["settling"]:
                scorer.update(result["anomalous"], row.get("fault_active"),
                              row.get("window_end"), row.get("fault_names", ""),
                              result["suspect"])
            if verbose:
                print(format_line(result, row))
        print(f"{name}: {scorer.summary()}")
        scorers[name] = scorer
        results[name] = scorer.metrics()
    if save_dir:
        save_results(save_dir, scorers, starts)
    return results


# Same columns, in the same order, as subscribe.py writes, so a live run's
# messages.csv can be replayed later with: python detector.py replay <file>
RAW_COLUMNS = [
    "received_at",
    "window_start", "window_end", "window_seconds", "window_samples",
    "temperature_C_mean", "temperature_C_min", "temperature_C_max",
    "pH_mean", "pH_min", "pH_max",
    "rpm_mean", "rpm_min", "rpm_max",
    "actuators_avg_heater_pwm", "actuators_avg_motor_pwm",
    "actuators_avg_acid_pwm", "actuators_avg_base_pwm",
    "dosing_l_acid", "dosing_l_base",
    "heater_energy_Wh",
    "photoevents",
    "setpoints_temperature_C", "setpoints_pH", "setpoints_rpm",
    "fault_active", "fault_names",
]

STATUS_EVERY_S = 10          # live display: one status line this often


class LiveDisplay:
    """Turns the detector's per-second results into a few readable lines.

    Prints a line when an alarm starts, when it names a new suspect, and when it
    ends, plus a short status line every STATUS_EVERY_S seconds. Returns the lines
    instead of printing them, so it can be tested without a connection.
    """

    def __init__(self, scorer, scoring):
        self.scorer, self.scoring = scorer, scoring
        self.t0 = None
        self.alarm_start = None
        self.alarm_suspects = []
        self.settling = False
        self.n = 0

    def clock(self, t):
        s = max(0, int(round(t - self.t0)))
        return f"{s // 60:3d}:{s % 60:02d}"

    def update(self, result, row):
        t = row.get("window_end")
        if t is None:
            return []
        if self.t0 is None:
            self.t0 = t
        self.n += 1
        lines, stamp = [], self.clock(t)
        names = [s for s in (result["suspect"] or "").split(";") if s]

        if result["settling"] and not self.settling:
            sp = (f"{row.get('setpoints_temperature_C')} degC, pH {row.get('setpoints_pH')}, "
                  f"{row.get('setpoints_rpm')} rpm")
            if result.get("settling_reason") == "new":
                lines.append(f"[{stamp}]  Setpoints ({sp}) differ from training - learning "
                             f"the normal motor/heater/pump levels for {RELEARN_S} s")
            else:
                lines.append(f"[{stamp}]  Setpoints changed to {sp} - pausing {SETTLE_S} s "
                             f"while the controller settles")
        elif self.settling and not result["settling"]:
            lines.append(f"[{stamp}]  Settled, detecting again")
        self.settling = result["settling"]

        if result["anomalous"] and self.alarm_start is None:
            self.alarm_start, self.alarm_suspects = t, list(names)
            lines.append(f"[{stamp}]  >>> ANOMALY  suspected: {', '.join(names) or 'unknown'}")
        elif result["anomalous"]:
            new = [s for s in names if s not in self.alarm_suspects]
            if new:
                self.alarm_suspects += new
                lines.append(f"[{stamp}]      also suspected: {', '.join(new)}")
        elif self.alarm_start is not None:
            lasted = t - self.alarm_start
            lines.append(f"[{stamp}]  <<< cleared after {lasted:.0f} s "
                         f"({', '.join(self.alarm_suspects) or 'unknown'})")
            self.alarm_start, self.alarm_suspects = None, []

        if self.n % STATUS_EVERY_S == 0:
            state = ("ANOMALY" if result["anomalous"]
                     else "settling" if result["settling"] else "normal")
            line = (f"[{stamp}]  {state:8s} score {result['score']:5.2f}   "
                    f"T={row.get('temperature_C_mean', float('nan')):6.2f}  "
                    f"pH={row.get('pH_mean', float('nan')):5.2f}  "
                    f"rpm={row.get('rpm_mean', float('nan')):6.0f}   "
                    f"alarms so far: {len(self.scorer.alarms)}")
            # A latched sensor bias keeps the alarm on even when the score is low.
            latched = [k for k, v in result["latched"].items() if v]
            if latched:
                line += f"   ({' + '.join(latched)} sensor step held)"
            if self.scoring and row.get("fault_active") is not None:
                m = self.scorer.metrics()
                line += f"   TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}"
            lines.append(line)
        return lines


def live(stream, save_dir, scoring=True, verbose=False):
    from datetime import datetime
    from paho.mqtt import client as mqtt

    topic = f"bioreactor_sim/{stream}/telemetry/summary"
    detector, scorer = load_detector(), Scorer()
    display = LiveDisplay(scorer, scoring)
    run_name = f"live_{stream}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir = save_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Raw copy of every message, in subscribe.py's format (replayable later).
    raw_file = open(out_dir / "messages.csv", "w", newline="")
    raw = csv.DictWriter(raw_file, fieldnames=RAW_COLUMNS, extrasaction="ignore", restval="")
    raw.writeheader()
    start = {}
    seen = [0]

    def save():
        raw_file.flush()
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
            save_results(out_dir, {run_name: scorer}, start)

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            client.subscribe(topic)
            print(f"Connected, detecting on {topic}")
            print(f"Scoring against labels: {'on' if scoring else 'off (--no-score)'}")
            print(f"Saving to {out_dir}")
            print(f"Status every {STATUS_EVERY_S} s; alarms are shown as they happen.\n")
        else:
            print(f"Failed to connect, reason code {reason_code}")

    def on_disconnect(client, userdata, flags, reason_code, properties):
        print(f"Disconnected ({reason_code}), reconnecting...")

    def on_message(client, userdata, msg):
        try:
            row = row_from_message(json.loads(msg.payload.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        raw.writerow({**row, "received_at": round(time.time(), 3),
                      "fault_active": "" if row["fault_active"] is None else row["fault_active"]})
        start.setdefault(run_name, row.get("window_end"))
        result = detector.update(row)
        actual = row.get("fault_active") if scoring else None
        if not result["settling"]:
            scorer.update(result["anomalous"], actual,
                          row.get("window_end"), row.get("fault_names", ""), result["suspect"])
        if verbose:
            print(format_line(result, row))
        else:
            for line in display.update(result, row):
                print(line)
        # Save every 10 s, so results survive PyCharm's stop button (which may not
        # give the program a chance to run any clean-up code).
        seen[0] += 1
        if seen[0] % 10 == 0:
            save()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    try:
        client.connect("engf0001.cs.ucl.ac.uk", 1883)
    except OSError as e:
        raw_file.close()
        sys.exit(f"Could not reach the MQTT server ({e}). Check the network - "
                 f"campus Wi-Fi may block port 1883.")
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        pass
    finally:
        save()
        raw_file.close()
        print(f"\nStopped after {seen[0]} messages, {len(scorer.alarms)} alarms.")
        if scoring and scorer.metrics()["samples"]:
            print(f"Final score: {scorer.summary()}")
        print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "help"
    args = sys.argv[2:]
    flags = {a for a in args if a.startswith("-")}
    args = [a for a in args if not a.startswith("-")]
    results_dir = PROJECT_DIR / "results"
    if mode == "train":
        baseline = sorted(glob.glob(str(DATA_DIR / "nofaults_*.csv")))
        everything = sorted(glob.glob(str(DATA_DIR / "*.csv")))
        train(baseline, everything)
    elif mode == "replay":
        replay(args or sorted(glob.glob(str(DATA_DIR / "*fault*_*.csv"))),
               verbose="-v" in flags,
               save_dir=results_dir if "--save" in flags else None)
    elif mode == "live":
        live(args[0] if args else "single_fault", results_dir,
             scoring="--no-score" not in flags, verbose="-v" in flags)
    else:
        print(__doc__)
