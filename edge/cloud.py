"""PetPass cloud link: sends status and events to IoT Hub, uploads snapshots,
answers Lock/Unlock, and keeps events in a local queue while offline."""
import json, sqlite3, threading, time
from pathlib import Path
from azure.iot.device import IoTHubDeviceClient, Message, MethodResponse
from azure.storage.blob import BlobClient

DATA_DIR = Path.home() / "petpass-data"            # outside the repo
METHODS = {"lock", "unlockTemporary", "setGlobalLock", "clearFault", "setPetAccess", "reseatLatch"}


class Cloud:
    def __init__(self, conn_str, latch):
        self.latch = latch
        DATA_DIR.mkdir(exist_ok=True)
        self.db = sqlite3.connect(DATA_DIR / "outbox.db", check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS outbox (id INTEGER PRIMARY KEY, body TEXT, jpeg TEXT)")
        self.db_lock = threading.Lock()
        self.client = IoTHubDeviceClient.create_from_connection_string(
            conn_str, websockets=True)              # port 443: works on campus Wi-Fi
        self.client.on_method_request_received = self._on_method
        self.client.connect()

    @property
    def online(self):
        return self.client.connected

    # ---------- sending
    def _send(self, body):                          # keep each message < 0.5 KB
        m = Message(json.dumps(body))
        m.content_type, m.content_encoding = "application/json", "utf-8"
        self.client.send_message(m)

    def _upload(self, event_id, jpeg_path):
        info = self.client.get_storage_info_for_blob(f"{event_id}.jpg")
        url = (f"https://{info['hostName']}/{info['containerName']}/"
               f"{info['blobName']}{info['sasToken']}")
        try:
            with open(jpeg_path, "rb") as f:
                BlobClient.from_blob_url(url).upload_blob(f, overwrite=True)
            self.client.notify_blob_upload_status(info["correlationId"], True, 200, "OK")
        except Exception:
            self.client.notify_blob_upload_status(info["correlationId"], False, 500, "upload failed")
            raise
        return info["blobName"]                    # "petpass-01/<event_id>.jpg"

    def _deliver(self, event, jpeg_path):
        event = dict(event)
        if jpeg_path:
            event["snapshot_blob"] = self._upload(event["event_id"], jpeg_path)
        self._send({"type": "event", **event})

    def _queued(self):
        with self.db_lock:
            return self.db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]

    def _queue(self, event, jpeg_path):
        with self.db_lock:
            self.db.execute("INSERT INTO outbox (body, jpeg) VALUES (?, ?)",
                            (json.dumps(event), jpeg_path))
            self.db.commit()

    def send_event(self, event, jpeg_path=None):
        """event: event_id, ts, pet_id, ... (no snapshot_blob). Returns 'sent' or 'queued'."""
        if not self.online or self._queued():       # offline, or older events still waiting: keep order
            self._queue(event, jpeg_path)
            return "queued"
        try:
            self._deliver(event, jpeg_path)
            return "sent"
        except Exception:
            self._queue(event, jpeg_path)
            return "queued"

    def send_status(self, state):
        """Never queued: an old status is useless. Returns True if sent."""
        if not self.online:
            return False
        try:
            self._send({"type": "status", **state})
            return True
        except Exception:
            return False

    def flush_outbox(self):
        """Resend queued events oldest first, at most 1 per second. Returns how many went out."""
        sent = 0
        while self.online:
            with self.db_lock:
                row = self.db.execute("SELECT id, body, jpeg FROM outbox ORDER BY id LIMIT 1").fetchone()
            if not row:
                break
            try:
                self._deliver(json.loads(row[1]), row[2])
            except Exception:
                break                               # still offline; try again later
            with self.db_lock:
                self.db.execute("DELETE FROM outbox WHERE id = ?", (row[0],))
                self.db.commit()
            sent += 1
            time.sleep(1)                           # protects the 8,000 messages/day cap
        return sent

    # ---------- commands from the web page
    def _on_method(self, req):
        if req.name not in METHODS:
            status, payload = 404, {"reason": "unknown method"}
        else:
            ok, lock_state, reason = self.latch.handle(req.name, req.payload or {})
            status, payload = (200, {"lock": lock_state}) if ok else (409, {"reason": reason})
        self.client.send_method_response(MethodResponse.create_from_method_request(req, status, payload))

    def close(self):
        self.client.shutdown()