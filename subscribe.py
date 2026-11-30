from paho.mqtt import client as mqtt
import json

broker = "engf0001.cs.ucl.ac.uk"
port = 1883
topic= "bioreactor_sim/nofaults/telemetry/summary"


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"Connected to MQTT Broker: {broker}")
        client.subscribe(topic)
        print(f"Subscribed to {topic}")
    else:
        print(f"Failed to connect, return code {reason_code}")

def on_message(client, userdata, msg):
    data = json.loads(msg.payload.decode("utf-8"))

    t = data["window"]["end"]
    temp = data["temperature_C"]["mean"]
    ph = data["pH"]["mean"]
    rpm = data["rpm"]["mean"]
    heater = data["actuators_avg"]["heater_pwm"]
    faults = data.get("faults", {}).get("last_active", [])

    print(f"t={t}  T={temp:.3f}°C  pH={ph:.3f}  RPM={rpm:.1f} heater={heater:.3f}  faults={faults}")
    

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

client.connect(broker, port)
client.loop_forever()