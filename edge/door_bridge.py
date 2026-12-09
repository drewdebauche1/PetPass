"""Connects Thy's door program (~/petpass_hardware/main.py) to the PetPass cloud
without changing her door logic.

main.py calls start_cloud_bridge(door, decisions) once, right after it builds
them. After that:

  - every DoorEvent her state machine emits is also put on a queue. This is
    instant and never blocks her control loop.
  - a background thread sends events and status to IoT Hub, and keeps events
    on disk (~/petpass-data/outbox.db) while the internet is down.
  - commands from the web page use her existing controls:
        lock            -> cancel a pending remote unlock (the door relocks
                           by itself after a passage)
        unlockTemporary -> decisions.request_test_unlock(2): arms one unlock; her
                           state machine then keeps the door open up to its
                           own 10 s timeout and relocks after the passage
        setGlobalLock   -> decisions.set_global_lock(on)
        clearFault      -> door.acknowledge_fault()
  - when the model recognizes a stray animal (a label in STRAY_LABELS, e.g. the
    raccoon), a "stray" event with a snapshot goes to the web page, which shows a
    warning. At most one per STRAY_EVERY seconds. This does not change what the
    door does: classify_frame() still returns exactly what it returned before.
        setPetAccess    -> remembers "indoor_only" or "outdoor_allowed" for one pet
                           (~/petpass-data/pet_access.json). The bridge only stores it:
                           the decision code enforces it by asking
                           bridge.keeps_indoors(pet_id) before unlocking for a pet
                           that is on the indoor side.

If anything here fails, it is logged and the door keeps running offline,
exactly as before (the project's offline requirement).
"""
import json
import logging
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from cloud import Cloud, DATA_DIR
from run_cloud import load_secret

log = logging.getLogger("petpass.cloud_bridge")

SW_VERSION = "door-0.1"
STATUS_EVERY = 60          # seconds between regular status messages
UNLOCK_ARM_S = 2           # remote unlock is armed just long enough to open the door once;
                           # a longer window would reopen it after the pet passes
PET_MEMORY_S = 30          # a recognition within this many seconds is attached to the crossing
RETRY_S = 15               # wait between connection attempts while offline
SNAP_DIR = DATA_DIR / "snapshots"
# Labels the model gives an animal that is not one of the owner's pets. Must match the
# model's class names; keep the same list in cloud/function_app.py and static/index.html.
STRAY_LABELS = ("raccoon", "racoon", "stray", "opossum", "possum", "skunk", "squirrel", "fox", "coyote")
STRAY_EVERY = 60           # seconds between stray warnings (protects the 8,000 messages/day cap)
ACCESS_FILE = DATA_DIR / "pet_access.json"

# The door states from door_state_machine.py
LOCKED, UNLOCKED, PASSAGE, WAIT_CLOSE, FAULT = "LOCKED", "UNLOCKED", "PASSAGE", "WAIT_CLOSE", "FAULT"


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_ms(t):
    # status uses milliseconds, so two state changes in the same second are both kept
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class CloudBridge:
    """Looks like a latch to cloud.Cloud (handle() and state()), but drives Thy's objects."""

    def __init__(self, door, decisions):
        self.door = door
        self.decisions = decisions
        self.events = queue.Queue(maxsize=1000)
        self._last_pet = None      # (time, pet_id, confidence, frame) from the last real recognition
        self._remote_at = None     # time of the last remote unlock from the web page
        self._stray_at = 0.0       # time of the last stray warning sent
        recognizer = getattr(decisions, "recognizer", None)
        self.model_version = (recognizer.metadata.get("model_version", "unknown")
                              if recognizer is not None else "none")
        try:                       # pet_id -> "indoor_only" | "outdoor_allowed", set from the web page
            self.pet_access = json.loads(ACCESS_FILE.read_text())
        except (OSError, ValueError):
            self.pet_access = {}

    def keeps_indoors(self, pet_id):
        """True if the owner set this pet to 'Keep indoors' on the web page."""
        return self.pet_access.get(pet_id) == "indoor_only"

    # ---------- called from Thy's control loop: must be instant
    def put(self, ev):
        try:
            self.events.put_nowait(ev)
        except queue.Full:
            log.warning("cloud queue full; dropping %s", ev)

    def watch_recognitions(self):
        """Remember the last recognized pet and its frame, so the next crossing can say
        which pet it was and carry a snapshot. classify_frame() returns exactly what it
        returned before; this only looks at the result."""
        original = self.decisions.classify_frame

        def classify_frame(frame=None):
            pet_id, confidence = original(frame)
            if pet_id is not None and frame is not None:
                self._last_pet = (time.time(), pet_id, confidence, frame)
            try:
                self._warn_if_stray(pet_id, confidence, frame)
            except Exception:                  # a warning must never disturb the door
                log.exception("stray warning failed")
            return pet_id, confidence

        self.decisions.classify_frame = classify_frame

    def _warn_if_stray(self, pet_id, confidence, frame):
        label = str(pet_id or "").lower()
        if not (label in STRAY_LABELS or label.startswith("stray")):
            return
        now = time.time()
        if now - self._stray_at < STRAY_EVERY:
            return
        self._stray_at = now
        self.put(SimpleNamespace(type="stray", ts=now, pet_id=str(pet_id),
                                 confidence=confidence, frame=frame))

    # ---------- the latch interface used by cloud.Cloud (runs in the SDK's thread)
    def _lock_word(self):
        state = self.door.state
        if state == LOCKED:
            return "locked"
        if state == FAULT:
            return "fault"
        return "unlocked"            # UNLOCKED, PASSAGE, WAIT_CLOSE

    def handle(self, name, payload):
        state = self.door.state
        if name == "setGlobalLock":
            self.decisions.set_global_lock(bool(payload.get("on")))
            return True, self._lock_word(), ""
        if name == "unlockTemporary":
            if self.decisions.global_lock:
                return False, self._lock_word(), "global lock is on"
            if state == FAULT:
                return False, self._lock_word(), "door is in FAULT; press Clear fault first"
            if state != LOCKED:
                return False, self._lock_word(), "door is already open or a pet is passing"
            self._remote_at = time.time()
            self.decisions.request_test_unlock(UNLOCK_ARM_S)
            return True, "unlocking", ""
        if name == "lock":
            # Cancel a remote unlock that hasn't been used yet. The door never stays
            # open: after a passage or 10 s it relocks by itself.
            self.decisions._temp_unlock_expires_at = None
            if state == LOCKED:
                return True, "locked", ""
            return False, self._lock_word(), "door relocks by itself once the flap is clear"
        if name == "clearFault":
            if state != FAULT:
                return False, self._lock_word(), "there is no fault to clear"
            self.door.acknowledge_fault()
            return True, "fault acknowledged; relocks once both beams are clear", ""
        if name == "setPetAccess":
            pet_id, access = str(payload.get("pet_id") or ""), payload.get("access")
            if not pet_id or access not in ("indoor_only", "outdoor_allowed"):
                return False, self._lock_word(), "bad pet access setting"
            self.pet_access[pet_id] = access
            try:
                DATA_DIR.mkdir(exist_ok=True)
                ACCESS_FILE.write_text(json.dumps(self.pet_access))
            except OSError:
                log.exception("could not save pet access; it is kept until restart")
            return True, self._lock_word(), ""
        return False, self._lock_word(), "unknown command"

    def state(self):
        return {
            "lock": self._lock_word(),
            "door_state": self.door.state,
            "global_lock": bool(self.decisions.global_lock),
            "location": self.door.location or "unknown",
            "fault_code": getattr(self.door, "_fault_code", None) or "",
        }

    # ---------- turning a DoorEvent into the cloud event message
    def _save_jpeg(self, event_id, frame):
        try:
            import cv2
            SNAP_DIR.mkdir(parents=True, exist_ok=True)
            path = SNAP_DIR / f"{event_id}.jpg"
            if cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 80]):
                return str(path)
        except Exception:
            log.exception("could not save snapshot")
        return None

    def to_message(self, ev):
        event_id = str(uuid.uuid4())
        msg = {"event_id": event_id, "ts": _iso(ev.ts), "kind": ev.type,
               "model_version": self.model_version}
        if ev.type == "fault":
            msg.update(pet_id="", direction="", result="fault", decision="fault",
                       location=self.door.location or "unknown", code=ev.code or "")
            return msg, None
        if ev.type == "stray":                 # made by _warn_if_stray, not by the door
            msg.update(pet_id=ev.pet_id, direction="", result="stray", decision="alert",
                       confidence=round(float(ev.confidence), 3))
            jpeg = self._save_jpeg(event_id, ev.frame) if ev.frame is not None else None
            return msg, jpeg

        msg.update(direction=ev.direction or "unknown", result=ev.result or "",
                   location=ev.location or "unknown", decision="unlock")
        jpeg = None
        if self._remote_at and ev.ts - self._remote_at < PET_MEMORY_S:
            msg.update(pet_id="remote-unlock", confidence=1.0)
        elif self._last_pet and ev.ts - self._last_pet[0] < PET_MEMORY_S:
            _, pet_id, confidence, frame = self._last_pet
            msg.update(pet_id=pet_id, confidence=round(float(confidence), 3))
            jpeg = self._save_jpeg(event_id, frame)
        else:
            msg.update(pet_id="unknown")
        return msg, jpeg

    # ---------- background thread
    def run(self):
        try:
            conn = load_secret()
        except SystemExit as err:              # ~/petpass.env missing or wrong
            log.error("cloud link off: %s", err)
            return

        cloud = None
        while cloud is None:                   # the door runs normally while this retries
            try:
                cloud = Cloud(conn, self)
                log.info("cloud link connected to IoT Hub as petpass-01")
            except Exception as err:
                log.warning("cloud not reachable yet (%s); retrying in %d s", err, RETRY_S)
                time.sleep(RETRY_S)

        last_status, last_state = 0.0, None
        while True:
            try:
                while True:
                    try:
                        ev = self.events.get_nowait()
                    except queue.Empty:
                        break
                    msg, jpeg = self.to_message(ev)
                    log.info("cloud event %s (%s, %s)", cloud.send_event(msg, jpeg),
                             msg["kind"], msg.get("result"))

                state = self.state()
                if time.time() - last_status >= STATUS_EVERY or state != last_state:
                    cloud.send_status({"ts": _iso_ms(time.time()), **state, "sw_version": SW_VERSION})
                    if state != last_state:
                        log.info("cloud status: door %s", state["door_state"])
                    last_status, last_state = time.time(), state

                cloud.flush_outbox()
            except Exception:
                log.exception("cloud link problem; continuing")
            time.sleep(0.5)                    # a door change reaches the cloud within ~0.5 s


def start_cloud_bridge(door, decisions):
    """Called once from main.py. Returns immediately; the cloud work runs in a daemon thread."""
    for noisy in ("azure", "azure.iot.device", "paho", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    bridge = CloudBridge(door, decisions)
    bridge.watch_recognitions()

    original_on_event = door.on_event

    def on_event(ev):
        original_on_event(ev)      # Thy's handler runs first, unchanged
        bridge.put(ev)

    door.on_event = on_event
    threading.Thread(target=bridge.run, name="petpass-cloud", daemon=True).start()
    log.info("cloud bridge started")
    return bridge
