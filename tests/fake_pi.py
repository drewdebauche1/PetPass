# Pretends to be the Pi: 3 status messages and 2 events. Run from the laptop only.
import os, json, time, uuid
from datetime import datetime, timezone
from azure.iot.device import IoTHubDeviceClient, Message

def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

client = IoTHubDeviceClient.create_from_connection_string(
    os.environ["IOTHUB_DEVICE_CONN"], websockets=True)
client.connect()

def send(body):
    m = Message(json.dumps(body))
    m.content_type, m.content_encoding = "application/json", "utf-8"
    client.send_message(m)
    print("sent", body["type"])

for i in range(3):
    send({"type": "status", "ts": now(), "lock": "locked", "flap": "closed", "sw_version": "fake-0.1"})
    if i < 2:
        send({"type": "event", "event_id": str(uuid.uuid4()), "ts": now(), "pet_id": "test-cat",
              "direction": "in", "result": "recognized", "decision": "unlock",
              "confidence": 0.93, "model_version": "fake"})
    time.sleep(5)

client.shutdown()