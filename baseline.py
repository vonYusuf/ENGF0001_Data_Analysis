import json
import statistics
from paho.mqtt import client as mqtt

BROKER = "engf0001.cs.ucl.ac.uk"
PORT = 1883
TOPIC = "bioreactor_sim/nofaults/telemetry/summary"
TARGET_SAMPLES = 120
OUTPUT_FILE = "baseline.json"

records = {
    "temperature_C": [],
    "pH": [],
    "rpm": [],
    "heater_pwm": []
}

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"Connected to MQTT Broker: {BROKER}")
        client.subscribe(TOPIC)
        print(f"Subscribed to {TOPIC}")
    else:
        print(f"Failed to connect, return code {reason_code}")

def on_message(client, userdata, msg):
    data = json.loads(msg.payload.decode("utf-8"))
    
    temp = data["temperature_C"]["mean"]
    ph = data["pH"]["mean"]
    rpm = data["rpm"]["mean"]
    heater = data["actuators_avg"]["heater_pwm"]
    
    records["temperature_C"].append(temp)
    records["pH"].append(ph)
    records["rpm"].append(rpm)
    records["heater_pwm"].append(heater)
    
    count = len(records["temperature_C"])
    print(f"[{count}/{TARGET_SAMPLES}] T={temp:.3f}°C | pH={ph:.3f} | RPM={rpm:.1f} | Heater={heater:.3f}")
    
    if count >= TARGET_SAMPLES:
        baseline = {}
        for key, values in records.items():
            mean_val = statistics.mean(values)
            std_val = max(statistics.stdev(values), 1e-6)
            baseline[key] = {
                "mean": mean_val,
                "std": std_val
            }
        
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(baseline, f, indent=4)
            
        print(f"\nrecording is done: {OUTPUT_FILE}")
        print(json.dumps(baseline, indent=4))
        client.disconnect()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT)
client.loop_forever()