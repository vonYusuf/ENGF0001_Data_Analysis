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
    python detector.py live single_fault                  # run live on an MQTT stream
"""
import csv
import glob
import json
import math
import sys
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
WINDOW_N = 6               # look at the last N samples...
ALARM_K = 2                # ...raise the alarm if at least K of them are above threshold
CLEAR_K = 1                # ...clear it once at most CLEAR_K of them are above threshold
SETTLE_S = 180             # after a setpoint change: ignore this many seconds of transient
RELEARN_S = 60             # ...and re-learn actuator levels from the last RELEARN_S of it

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
LATCH_MAX_S = 600          # give up on a latch if no opposite step is seen in this time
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
            out[name] = sum(buf) / len(buf) if buf else None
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

    params = {"heat_model": heat_model, "features": {}, "samples": len(rows),
              "baseline_files": [Path(p).name for p in baseline_paths],
              "model_files": [Path(p).name for p in model_paths]}
    print(f"\nBaseline from {len(rows)} fault-free samples:")
    for name, values in series.items():
        centre = median(values)
        sigma = 1.4826 * median([abs(v - centre) for v in values])
        # Guard against a near-zero MAD (e.g. pumps that are usually off).
        std = math.sqrt(sum((v - centre) ** 2 for v in values) / max(len(values) - 1, 1))
        sigma = max(sigma, 0.25 * std, 1e-9)
        threshold = THRESHOLD_MARGIN * quantile([abs(v - centre) / sigma for v in values],
                                                FEATURE_QUANTILE)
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

    def __init__(self):
        self.sign = 0           # 0 = not latched, -1 / +1 = direction of the opening step
        self.age = 0
        self.last_step_sign = 0
        self.since_step = 0

    def update(self, step, blip_back=False):
        """step: signed size of a step this sample (0 if none). Returns True while latched."""
        self.since_step += 1
        direction = (1 if step > 0 else -1) if step else 0
        # Ignore the rest of a step we have already acted on.
        if direction and direction == self.last_step_sign and self.since_step <= self.CONTINUATION_S:
            direction = 0
        if self.sign == 0:
            if direction:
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
        self.settle_left = 0
        self.relearn = {name: deque(maxlen=RELEARN_S) for name in LEVEL_FEATURES}
        self.temps = deque(maxlen=3)              # last 3 temperature readings
        self.temp_latch, self.ph_latch = Latch(), Latch()
        # Seconds left during which a loop's features may not vote, because a sensor
        # step that the latch has already explained is still passing through them.
        self.quiet = {"temperature": 0, "pH": 0}

    def _check_setpoints(self, row):
        sp = (row.get("setpoints_temperature_C"), row.get("setpoints_pH"),
              row.get("setpoints_rpm"))
        if self.setpoints is not None and sp != self.setpoints:
            # Legitimate change: let the controller settle, then re-learn actuator levels.
            self.settle_left = SETTLE_S
            for buf in self.relearn.values():
                buf.clear()
            self.recent.clear()
            self.alarm = False
            self.temp_latch.reset()
            self.ph_latch.reset()
        self.setpoints = sp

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
        temp_latched = self.temp_latch.update(temp_step)

        ph_err = _diff(row, "pH_mean", "setpoints_pH")
        ph_step = ph_err if ph_err is not None and abs(ph_err) > PH_STEP else 0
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
            if name in self.active and not self.quiet.get(SUSPECTS[name]):
                ratio[name] = abs(z[name]) / f["threshold"]
        score = max(ratio.values()) if ratio else 0.0
        top = max(ratio, key=ratio.get) if ratio else None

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
# Scoring against labels
# ---------------------------------------------------------------------------
class Scorer:
    """Per-sample confusion matrix plus per-fault-event detection and delay."""

    def __init__(self):
        self.tp = self.tn = self.fp = self.fn = 0
        self.events = []          # one dict per continuous fault period
        self._current = None

    def update(self, predicted, actual, t=None):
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
            if self._current is None:
                self._current = {"start": t, "detected_at": None}
                self.events.append(self._current)
            if predicted and self._current["detected_at"] is None:
                self._current["detected_at"] = t
        else:
            self._current = None

    def metrics(self):
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        caught = [e for e in self.events if e["detected_at"] is not None]
        delays = [e["detected_at"] - e["start"] for e in caught
                  if e["start"] is not None]
        return {"tp": self.tp, "tn": self.tn, "fp": self.fp, "fn": self.fn,
                "precision": p, "recall": r, "f1": f1,
                "events": len(self.events), "events_caught": len(caught),
                "mean_delay_s": sum(delays) / len(delays) if delays else None}

    def summary(self):
        m = self.metrics()
        delay = f"{m['mean_delay_s']:.1f}s" if m["mean_delay_s"] is not None else "-"
        return (f"TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}  "
                f"precision={m['precision']:.3f} recall={m['recall']:.3f} F1={m['f1']:.3f}  "
                f"faults caught={m['events_caught']}/{m['events']} (mean delay {delay})")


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
def replay(paths, verbose=False, features=None):
    results = {}
    for path in paths:
        detector, scorer = load_detector(features), Scorer()
        for row in load_rows([path]):
            result = detector.update(row)
            if not result["settling"]:
                scorer.update(result["anomalous"], row.get("fault_active"), row.get("window_end"))
            if verbose:
                print(format_line(result, row))
        print(f"{Path(path).name}: {scorer.summary()}")
        results[Path(path).name] = scorer.metrics()
    return results


def live(stream):
    from paho.mqtt import client as mqtt

    topic = f"bioreactor_sim/{stream}/telemetry/summary"
    detector, scorer = load_detector(), Scorer()

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            client.subscribe(topic)
            print(f"Connected, detecting on {topic}")
        else:
            print(f"Failed to connect, reason code {reason_code}")

    def on_disconnect(client, userdata, flags, reason_code, properties):
        print(f"Disconnected ({reason_code}), reconnecting...")

    def on_message(client, userdata, msg):
        try:
            row = row_from_message(json.loads(msg.payload.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        result = detector.update(row)
        if not result["settling"]:
            scorer.update(result["anomalous"], row.get("fault_active"), row.get("window_end"))
        line = format_line(result, row)
        if row.get("fault_active") is not None:
            line += f"  | {scorer.summary()}"
        print(line)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.connect("engf0001.cs.ucl.ac.uk", 1883)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print(f"\nFinal score: {scorer.summary()}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "help"
    args = sys.argv[2:]
    if mode == "train":
        baseline = sorted(glob.glob(str(DATA_DIR / "nofaults_*.csv")))
        everything = sorted(glob.glob(str(DATA_DIR / "*.csv")))
        train(baseline, everything)
    elif mode == "replay":
        verbose = "-v" in args
        files = [a for a in args if a != "-v"]
        replay(files or sorted(glob.glob(str(DATA_DIR / "*fault*_*.csv"))), verbose)
    elif mode == "live":
        live(args[0] if args else "single_fault")
    else:
        print(__doc__)
