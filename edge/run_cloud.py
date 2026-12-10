"""Runs the PetPass cloud link on the Pi.

  python run_cloud.py                                # status + answers Lock/Unlock
  python run_cloud.py --test-events 20               # also a fake crossing every 20 s
  python run_cloud.py --test-events 20 --jpeg ~/test.jpg   # ...with a snapshot
"""
import argparse, os, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from cloud import Cloud
from fake_latch import FakeLatch     # swap for the real latch when Thy's code is ready

ENV_FILE = Path.home() / "petpass.env"
SW_VERSION = "edge-0.1"
STATUS_EVERY = 60                    # seconds


def load_secret():
    if not os.environ.get("IOTHUB_DEVICE_CONN") and ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.strip().startswith("IOTHUB_DEVICE_CONN="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                os.environ["IOTHUB_DEVICE_CONN"] = value
    conn = os.environ.get("IOTHUB_DEVICE_CONN", "")
    if not conn.startswith("HostName=") or "DeviceId=petpass-01" not in conn or "REAL_KEY" in conn:
        raise SystemExit("~/petpass.env is missing or wrong: it needs\n"
                         'IOTHUB_DEVICE_CONN="HostName=...;DeviceId=petpass-01;SharedAccessKey=..."')
    return conn


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_event():
    return {"event_id": str(uuid.uuid4()), "ts": now(), "pet_id": "test-cat", "direction": "in",
            "result": "recognized", "decision": "unlock", "confidence": 0.9, "model_version": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-events", type=int, default=0, metavar="SECONDS",
                    help="send a fake crossing every SECONDS (0 = never)")
    ap.add_argument("--jpeg", help="attach this JPEG to each fake crossing")
    args = ap.parse_args()
    jpeg = os.path.expanduser(args.jpeg) if args.jpeg else None

    latch = FakeLatch()
    cloud = Cloud(load_secret(), latch)
    print(now(), "connected to IoT Hub as petpass-01", flush=True)

    last_status, last_state, last_event = 0.0, None, 0.0
    try:
        while True:
            state = latch.state()
            if time.time() - last_status >= STATUS_EVERY or state != last_state:
                ok = cloud.send_status({"ts": now(), **state, "sw_version": SW_VERSION})
                print(now(), "status", state["lock"], "sent" if ok else "skipped (offline)", flush=True)
                last_status, last_state = time.time(), state
            if args.test_events and time.time() - last_event >= args.test_events:
                print(now(), "test event", cloud.send_event(test_event(), jpeg), flush=True)
                last_event = time.time()
            n = cloud.flush_outbox()
            if n:
                print(now(), f"resent {n} queued event(s)", flush=True)
            time.sleep(2)
    except KeyboardInterrupt:
        print("stopping")
    finally:
        cloud.close()


if __name__ == "__main__":
    main()