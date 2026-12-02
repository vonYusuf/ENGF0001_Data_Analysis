"""
Subscribe to one bioreactor simulator stream and log every message to a CSV file.

Usage (from PyCharm's ▶ button, or a terminal):
    python subscribe.py                 # logs the default stream (nofaults)
    python subscribe.py single_fault    # logs another stream

Each run creates a new file such as data/nofaults_20261130_143000.csv.
Stop with the red ■ button or Ctrl+C. Rows are flushed as they arrive, so the
file can be opened while the logger is still running.
"""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from paho.mqtt import client as mqtt

BROKER = "engf0001.cs.ucl.ac.uk"
PORT = 1883
STREAM = sys.argv[1] if len(sys.argv) > 1 else "nofaults"
TOPIC = f"bioreactor_sim/{STREAM}/telemetry/summary"

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / f"{STREAM}_{datetime.now():%Y%m%d_%H%M%S}.csv"

# Fixed column order, so every file has the same layout and the header never
# has to change mid-run. Names are the JSON keys joined with "_".
COLUMNS = [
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
    # Ground truth: for scoring only, never as an input to the detector.
    "fault_active", "fault_names",
]


def flatten(d, prefix=""):
    """Turn nested dicts into one level: {"pH": {"mean": 5}} -> {"pH_mean": 5}."""
    flat = {}
    for key, value in d.items():
        name = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten(value, name))
        else:
            flat[name] = value
    return flat


def message_to_row(data):
    faults = data.pop("faults", None) or {}
    row = flatten(data)
    active = faults.get("last_active") or []
    # Blank (not False) when the stream sends no labels, e.g. in the live demo.
    row["fault_active"] = (len(active) > 0) if "last_active" in faults else ""
    # Labels arrive as {"name": "therm_voltage_bias", "id": 3}; accept plain strings too.
    row["fault_names"] = ";".join(
        f.get("name", str(f)) if isinstance(f, dict) else str(f) for f in active)
    row["received_at"] = round(time.time(), 3)
    return row


csv_file = open(CSV_PATH, "w", newline="")
writer = csv.DictWriter(csv_file, fieldnames=COLUMNS, extrasaction="ignore", restval="")
writer.writeheader()
rows_written = 0


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"Connected to MQTT broker: {BROKER}")
        client.subscribe(TOPIC)
        print(f"Subscribed to {TOPIC}")
        print(f"Logging to {CSV_PATH}")
    else:
        print(f"Failed to connect, reason code {reason_code}")


def on_message(client, userdata, msg):
    global rows_written
    try:
        data = json.loads(msg.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        print(f"Skipping unreadable message: {e}")
        return

    row = message_to_row(data)
    writer.writerow(row)
    csv_file.flush()
    rows_written += 1

    # Short progress line so you can see it is alive.
    print(f"#{rows_written:5d}  t={row.get('window_end')}  "
          f"T={row.get('temperature_C_mean', float('nan')):.3f}  "
          f"pH={row.get('pH_mean', float('nan')):.3f}  "
          f"faults={row['fault_names'] or '-'}")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT)
try:
    client.loop_forever()
except KeyboardInterrupt:
    pass
finally:
    client.disconnect()
    csv_file.close()
    print(f"\nStopped. {rows_written} rows saved to {CSV_PATH}")
