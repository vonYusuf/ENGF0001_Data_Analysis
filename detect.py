import json
import math

from paho.mqtt import client as mqtt


BROKER = "engf0001.cs.ucl.ac.uk"
PORT = 1883

# Change this to "three_faults" when testing the other stream.
DATA_STREAM = "single_fault"
TOPIC = f"bioreactor_sim/{DATA_STREAM}/telemetry/summary"

BASELINE_FILE = "baseline.json"
Z_THRESHOLD = 3.0

FEATURES = ["temperature_C", "pH", "rpm", "heater_pwm"]

scores = {
    "TP": 0,
    "TN": 0,
    "FP": 0,
    "FN": 0
}


def load_baseline():
    with open(BASELINE_FILE, "r", encoding="utf-8") as file:
        baseline = json.load(file)

    for feature in FEATURES:
        if feature not in baseline:
            raise ValueError(f"Missing baseline for {feature}")

        mean = baseline[feature]["mean"]
        std = baseline[feature]["std"]

        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid baseline values for {feature}")

    return baseline


baseline = load_baseline()


def get_values(data):
    return {
        "temperature_C": data["temperature_C"]["mean"],
        "pH": data["pH"]["mean"],
        "rpm": data["rpm"]["mean"],
        "heater_pwm": data["actuators_avg"]["heater_pwm"]
    }


def get_z_scores(values):
    z_scores = {}

    for feature, value in values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid value for {feature}: {value}")

        mean = baseline[feature]["mean"]
        std = baseline[feature]["std"]

        z_scores[feature] = (value - mean) / std

    return z_scores


def update_scores(anomaly, fault_present):
    if anomaly and fault_present:
        scores["TP"] += 1
    elif not anomaly and not fault_present:
        scores["TN"] += 1
    elif anomaly and not fault_present:
        scores["FP"] += 1
    else:
        scores["FN"] += 1


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"Connected to MQTT broker: {BROKER}")
        client.subscribe(TOPIC)
        print(f"Subscribed to: {TOPIC}")
    else:
        print(f"Connection failed: {reason_code}")


def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode("utf-8"))
        values = get_values(data)
        z_scores = get_z_scores(values)
        print("Setpoints:", data.get("setpoints"))
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"Could not process message: {error}")
        return

    # Make the detection decision using measurements only.
    abnormal_features = [
        feature
        for feature, z in z_scores.items()
        if abs(z) > Z_THRESHOLD
    ]

    anomaly = len(abnormal_features) > 0

    if anomaly:
        print("\nALARM: anomaly detected")
        print("Abnormal features:", ", ".join(abnormal_features))
    else:
        print("\nNormal")

    print("Values:", ", ".join(
        f"{feature}={value:.3f}"
        for feature, value in values.items()
    ))

    print("Z-scores:", ", ".join(
        f"{feature}={z:.2f}"
        for feature, z in z_scores.items()
    ))

    # Fault labels are used only after the detection decision.
    faults = data.get("faults")

    if isinstance(faults, dict) and isinstance(faults.get("last_active"), list):
        active_faults = faults["last_active"]
        fault_present = len(active_faults) > 0

        update_scores(anomaly, fault_present)

        print("Active faults:", active_faults if active_faults else "none")
        print(
            f"TP={scores['TP']} | TN={scores['TN']} | "
            f"FP={scores['FP']} | FN={scores['FN']}"
        )
    else:
        print("Fault labels unavailable: sample not scored.")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT)
client.loop_forever()