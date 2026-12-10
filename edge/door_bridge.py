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
        clearFault      -> door.acknowledge_fault(). For the "flap never confirmed closed"
                           fault that alone cannot work: the door raises the fault again
                           on every tick while the flap switch is open, which cancels the
                           acknowledgement, and the engaged latch can be what keeps the
                           flap from swinging shut. So for that fault the bridge first
                           releases the latch, waits (up to FLAP_WAIT_S) for the flap
                           switch to read closed, and only then acknowledges; the state
                           machine then engages the latch and goes back to LOCKED.
        reseatLatch     -> the page's "Fix latch" button. In FAULT it does the same as
                           clearFault. While LOCKED it backs the servo off part of the
                           way (never to the released position) and drives it home again
                           with gpio.engage_latch().
  - when the model recognizes wildlife (model.json's wildlife_labels, e.g. the
    raccoon), a "stray" event with a snapshot goes to the web page, which shows a
    warning. Only the outdoor camera counts, and only after STRAY_FRAMES sightings in a
    row of the same animal, each at least STRAY_MIN_CONF sure, within STRAY_WINDOW_S
    seconds. At most one per STRAY_EVERY seconds. decision_stub.classify_frame()
    hides the wildlife label (it answers None), so the bridge watches
    recognizer.recognize_frame() instead; its result is passed on unchanged.
        setPetAccess    -> remembers "indoor_only" or "outdoor_allowed" for one pet or
                           for all of them (~/petpass-data/pet_access.json)
  - "Keep indoors" is enforced here, in the classify_frame() wrapper: when the model
    recognizes a pet that is set to indoor_only and that pet is not outdoors, the
    wrapper answers (None, 0.0), which decide() turns into "deny_unknown", so the door
    stays locked. Which side the pet is on comes from the camera that saw it (inner or
    outer); without a camera side, from its last confirmed crossing. A kept-indoors pet
    that is outdoors is still recognized, so it can come back in; after that crossing
    it is indoors and the door stays locked for it. The page gets a "blocked" event,
    at most one per pet per BLOCK_EVERY seconds. A remote unlock from the page is
    never blocked.
  - a fault is sent once, not on every 20 Hz tick, and an unlock that nobody used is
    sent as a "no_passage" event.

Emergency mode (no Wi-Fi). When the cloud link has been down for OFFLINE_AFTER_S,
or was never set up, the owner cannot reach the door, so until the link is back:
  - every pet is treated as "Keep indoors" (same rule as above: a pet at the outer
    camera is still let in, a pet at the inner camera is not let out);
  - a fault resets itself: after AUTO_WAIT_S in FAULT the latch opens for AUTO_OPEN_S
    (the normal 10 s opening) and closes again. If the fault is still there it tries
    again every AUTO_RETRY_S, at most AUTO_MAX_TRIES times, then leaves the door in
    FAULT for a person to look at.
Both stop by themselves when the link is back. Events from that time are kept in the
outbox and sent later, as before.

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
STRAY_EVERY = 60           # seconds between stray warnings (protects the 8,000 messages/day cap)
# How sure the door must be before it warns about a stray. Raise these to warn less often.
STRAY_MIN_CONF = 0.85      # the model must be at least this sure (it accepts a label from 0.65)
STRAY_FRAMES = 3           # this many sightings in a row of the same animal...
STRAY_WINDOW_S = 10        # ...within this many seconds (the model looks about twice a second)
BLOCK_EVERY = 300          # seconds between "kept indoors" events for the same pet: a pet that
                           # waits at the door all day must not use up the 8,000 messages/day cap
ACCESS_FILE = DATA_DIR / "pet_access.json"
LOCATION_FILE = DATA_DIR / "pet_location.json"
RESEAT_FRACTION = 0.35     # how far the latch backs off before closing again: 0 = not at all,
                           # 1 = all the way to the released position (the door would be unlocked)
# Emergency mode (no Wi-Fi)
OFFLINE_AFTER_S = 30       # the cloud link must be down this long before emergency mode starts
AUTO_WAIT_S = 5            # a fault must last this long before the door resets itself
AUTO_OPEN_S = 10           # the reset opens the latch this long (the normal opening), then closes it
AUTO_RETRY_S = 60          # wait between reset attempts for a fault that keeps coming back
AUTO_MAX_TRIES = 3         # after this many attempts the door stays in FAULT until someone checks it
FLAP_WAIT_S = 4.0          # clearing a flap fault: how long the latch stays released for the flap to close
RESEAT_PAUSE_S = 0.4       # time the servo gets to back off before it is driven home again
NO_PET = (None, 0.0)       # what classify_frame() answers for a kept-indoors pet: nobody recognized

# The door states from door_state_machine.py
LOCKED, UNLOCKED, PASSAGE, WAIT_CLOSE, FAULT = "LOCKED", "UNLOCKED", "PASSAGE", "WAIT_CLOSE", "FAULT"


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _side(*values):
    """'indoor', 'outdoor' or 'unknown'. Same rule as side() in cloud/function_app.py."""
    for value in values:
        text = str(value or "").lower()
        if text.startswith(("in", "en")):          # inside, indoor, in, enter, entry
            return "indoor"
        if text.startswith(("out", "ex")):         # outside, outdoor, out, exit
            return "outdoor"
    return "unknown"


def _not_crossed(result):
    # same words as notCrossed() in static/index.html
    text = str(result or "").lower().replace("no_pass", "nopass").replace("no pass", "nopass")
    return any(word in text for word in ("den", "reject", "block", "timeout", "timed", "fail",
                                         "abort", "uncertain", "nopass", "kept", "ambig", "retreat"))


def _read_json(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path, data):
    try:
        DATA_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(data))
    except OSError:
        log.exception("could not save %s; it is kept until restart", path.name)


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
        self._stray_run = (None, 0, 0.0)   # (label, sightings in a row, time of the first one)
        self._open_fault = None    # fault code already sent; the door repeats it every tick
        self._seen_by = (None, None)   # (frame, "inner" | "outer"): which camera took the last frame
        recognizer = getattr(decisions, "recognizer", None)
        self.model_version = (recognizer.metadata.get("model_version", "unknown")
                              if recognizer is not None else "none")
        self._blocked_at = {}      # pet_id -> time of the last "kept indoors" event sent
        self._cloud = None         # the cloud.Cloud link once run() has connected
        self._started = time.monotonic()
        self._link_lost_at = None  # when the cloud link was last seen going down
        self.offline = False       # True in emergency mode (no Wi-Fi), see the top of this file
        self._recovering = threading.Lock()   # one fault recovery at a time (button or automatic)
        self.pet_access = _read_json(ACCESS_FILE)      # pet_id -> "indoor_only" | "outdoor_allowed"
        self.pet_location = _read_json(LOCATION_FILE)  # pet_id -> "indoor" | "outdoor", from crossings

    def keeps_indoors(self, pet_id):
        """True if the owner set this pet to 'Keep indoors' on the web page, and for every
        pet in emergency mode (no Wi-Fi)."""
        return self.offline or self.pet_access.get(str(pet_id)) == "indoor_only"

    def blocks(self, pet_id, camera_side=None):
        """True if the door must stay locked for this pet: it is kept indoors and it is not
        outdoors. A kept-indoors pet that is outdoors is let back in.
        camera_side is "inner" or "outer" when we know which camera saw the pet."""
        if not self.keeps_indoors(pet_id):
            return False
        if camera_side == "outer":
            return False
        if camera_side == "inner":
            return True
        return self.pet_location.get(str(pet_id)) != "outdoor"

    def _remote_unlock_armed(self):
        expires = getattr(self.decisions, "_temp_unlock_expires_at", None)
        return bool(expires) and time.monotonic() < expires

    # ---------- called from Thy's control loop: must be instant
    def put(self, ev):
        if ev.type == "fault":
            # send each fault once, not on every 20 Hz tick
            if ev.code == self._open_fault:
                return
            self._open_fault = ev.code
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
            remote = self._remote_unlock_armed()   # then classify_frame() names any pet, not a seen one
            pet_id, confidence = original(frame)
            try:
                seen_frame, seen_side = self._seen_by
                camera_side = seen_side if frame is not None and frame is seen_frame else None
                blocked = pet_id is not None and not remote and self.blocks(pet_id, camera_side)
            except Exception:                  # the bridge must never disturb the door
                log.exception("keep-indoors check failed")
                blocked = False
            if blocked:
                self._note_blocked(pet_id, confidence)
                return NO_PET                  # decide() answers "deny_unknown": the door stays locked
            if pet_id is not None and frame is not None and not remote:
                self._last_pet = (time.time(), pet_id, confidence, frame)
            return pet_id, confidence

        self.decisions.classify_frame = classify_frame

    def watch_wildlife(self):
        """Warn the page when the model sees wildlife. The model's answer is passed on unchanged."""
        recognizer = getattr(self.decisions, "recognizer", None)
        if recognizer is None:
            return
        original = recognizer.recognize_frame

        def recognize_frame(frame, *args, **kwargs):
            result = original(frame, *args, **kwargs)
            try:
                seen_frame, seen_side = self._seen_by
                if frame is seen_frame and seen_side == "outer":   # strays are an outdoor matter
                    self._count_stray(result, frame)
            except Exception:                  # a warning must never disturb the door
                log.exception("stray warning failed")
            return result

        recognizer.recognize_frame = recognize_frame

    def watch_cameras(self):
        """Remember which camera (inner or outer) took each frame, so 'Keep indoors' knows
        which side the pet is on. CameraService.poll() returns exactly what it returned before."""
        try:
            from camera_service import CameraService
        except Exception:                      # no camera code or no OpenCV (e.g. --simulate)
            log.info("no camera service; keep-indoors uses the last crossing only")
            return
        original = CameraService.poll
        bridge = self

        def poll(camera):
            side, frame = original(camera)
            if frame is not None:
                bridge._seen_by = (frame, side)
            return side, frame

        CameraService.poll = poll

    def watch_timeouts(self):
        """Send an event when the door unlocks but nothing passes through.
        The state machine only logs this, so we watch _handle_unlocked: it
        behaves exactly as before; this only notices UNLOCKED -> WAIT_CLOSE."""
        door = self.door
        original = door._handle_unlocked

        def _handle_unlocked(snapshot):
            before = door.state
            result = original(snapshot)
            if before == UNLOCKED and door.state == WAIT_CLOSE:   # timeout, no passage
                self.put(SimpleNamespace(type="no_passage", direction=None, result="no_passage",
                                         location=door.location, code=None, ts=time.time()))
            return result

        door._handle_unlocked = _handle_unlocked

    def _note_blocked(self, pet_id, confidence):
        now = time.time()
        if now - self._blocked_at.get(pet_id, 0.0) < BLOCK_EVERY:
            return
        self._blocked_at[pet_id] = now
        log.info("kept indoors: door stays locked for %s", pet_id)
        self.put(SimpleNamespace(type="blocked", ts=now, pet_id=str(pet_id), confidence=confidence))

    def _count_stray(self, result, frame):
        """Warn only after STRAY_FRAMES confident sightings in a row of the same animal."""
        label = result.get("prediction")
        confidence = float(result.get("scores", {}).get(label, 0.0))
        if result.get("animal_type") != "wildlife" or confidence < STRAY_MIN_CONF:
            self._stray_run = (None, 0, 0.0)   # anything else breaks the run
            return
        now = time.time()
        run_label, count, started = self._stray_run
        if label != run_label or now - started > STRAY_WINDOW_S:
            run_label, count, started = label, 0, now
        count += 1
        self._stray_run = (run_label, count, started)
        if count >= STRAY_FRAMES:
            self._warn_stray(label, confidence, frame)

    def _warn_stray(self, pet_id, confidence, frame):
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
            return True, self._recover_fault(), ""
        if name == "reseatLatch":
            if state == FAULT:
                return True, self._recover_fault(), ""
            if state != LOCKED:
                return False, self._lock_word(), "the door is open; it locks by itself once the flap is clear"
            gpio = getattr(self.door, "gpio", None)
            if gpio is None or not hasattr(gpio, "engage_latch"):
                return False, self._lock_word(), "this door has no latch to move"
            self._reseat_latch(gpio)
            return True, "reseating", ""
        if name == "setPetAccess":
            # One pet: {"pet_id": ..., "access": ...}. Several: {"pets": {pet_id: access}}.
            # "all": access also covers every pet registered on this door, including the ones
            # the page has not seen yet (the "Lock for all pets" switch).
            # "locations": {pet_id: "indoor"|"outdoor"} is where the page last saw each pet;
            # it is used only for a pet this door has no crossing of its own for.
            wanted = payload.get("pets")
            if not isinstance(wanted, dict):
                wanted = {payload.get("pet_id"): payload.get("access")}
            wanted = {str(k): v for k, v in wanted.items() if k}
            if payload.get("all") is not None:
                known = list(getattr(self.decisions, "pets", {})) + list(self.pet_access)
                wanted.update({str(k): payload.get("all") for k in known})
            if not wanted or any(v not in ("indoor_only", "outdoor_allowed") for v in wanted.values()):
                return False, self._lock_word(), "bad pet access setting"
            self.pet_access.update(wanted)
            _write_json(ACCESS_FILE, self.pet_access)
            seen = payload.get("locations")
            if isinstance(seen, dict):
                new = {str(k): v for k, v in seen.items()
                       if v in ("indoor", "outdoor") and str(k) not in self.pet_location}
                if new:
                    self.pet_location.update(new)
                    _write_json(LOCATION_FILE, self.pet_location)
            return True, self._lock_word(), ""
        return False, self._lock_word(), "unknown command"

    def _flap_closed(self):
        return bool(self.door.gpio.flap_switch.value)

    def _recover_fault(self):
        """Clear a fault. See clearFault at the top of this file for why a flap fault needs more
        than door.acknowledge_fault()."""
        try:
            flap_fault = (getattr(self.door, "_fault_code", "") == "SWITCH_FAULT"
                          and not self._flap_closed())
        except Exception:                      # no gpio or no flap switch: plain acknowledge
            flap_fault = False
        if not flap_fault:
            self.door.acknowledge_fault()
            return "fault acknowledged; relocks once both beams are clear"

        def let_flap_close():
            if not self._recovering.acquire(blocking=False):
                return                                     # a recovery is already running
            try:
                self.door.gpio.release_latch()             # also stops the fault being raised again
                deadline = time.monotonic() + FLAP_WAIT_S
                while time.monotonic() < deadline and not self._flap_closed():
                    time.sleep(0.1)
                closed = self._flap_closed()
                time.sleep(0.3)                            # let the flap settle on its switch
                log.info("fault recovery: flap %s; locking again",
                         "closed" if closed else "still open after %.0f s" % FLAP_WAIT_S)
                if self.door.state == FAULT:
                    self.door.acknowledge_fault()          # the state machine engages the latch
            except Exception:
                log.exception("fault recovery failed")
            finally:
                self._recovering.release()

        threading.Thread(target=let_flap_close, name="petpass-fault-recovery", daemon=True).start()
        return "latch released so the flap can close; locking again"

    # ---------- emergency mode (no Wi-Fi): runs in its own thread, see the top of this file
    def _link_up(self):
        cloud = self._cloud
        try:
            return cloud is not None and bool(cloud.online)
        except Exception:
            return False

    def _update_offline(self):
        now = time.monotonic()
        if self._link_up():
            self._link_lost_at = None
            if self.offline:
                self.offline = False
                log.warning("cloud link is back: emergency mode OFF, the page's pet settings apply again")
            return
        if self._link_lost_at is None:         # link just went down, or the door has just started
            self._link_lost_at = self._started if self._cloud is None else now
        if not self.offline and now - self._link_lost_at >= OFFLINE_AFTER_S:
            self.offline = True
            log.warning("no cloud link for %d s: emergency mode ON, all pets are kept indoors "
                        "and faults reset themselves", OFFLINE_AFTER_S)

    def _auto_reset_fault(self):
        """The normal opening, then closed again. Returns True if the door left FAULT."""
        door, gpio = self.door, self.door.gpio
        if not self._recovering.acquire(blocking=False):
            return False
        try:
            log.warning("emergency mode: fault %s, opening the latch for %d s and closing it again",
                        getattr(door, "_fault_code", "") or "?", AUTO_OPEN_S)
            gpio.release_latch()
            time.sleep(AUTO_OPEN_S)
            if door.state == FAULT:
                door.acknowledge_fault()       # the state machine closes the latch and goes to LOCKED
                deadline = time.monotonic() + 2
                while door.state == FAULT and time.monotonic() < deadline:
                    time.sleep(0.1)
            if door.state == FAULT:
                # Still in FAULT (for example a beam is blocked, which cancels the acknowledgement).
                # Do not leave the door unlocked: close the latch unless something is in the doorway.
                if not (gpio.outer_beam.value or gpio.inner_beam.value):
                    gpio.engage_latch()
                else:
                    log.warning("emergency mode: a beam is blocked, latch left open for now")
            return door.state != FAULT
        except Exception:
            log.exception("emergency fault reset failed")
            return False
        finally:
            self._recovering.release()

    def watch_link(self):
        """Background thread for emergency mode. Never touches the door while the link is up."""
        fault_since, tries, next_try, healthy_since = None, 0, 0.0, None
        while True:
            try:
                self._update_offline()
                now = time.monotonic()
                if self.door.state != FAULT:
                    fault_since = None
                    healthy_since = healthy_since or now
                    if now - healthy_since > AUTO_RETRY_S:
                        tries = 0              # the door has been fine for a while: start counting again
                else:
                    healthy_since = None
                    fault_since = fault_since or now
                    if (self.offline and tries < AUTO_MAX_TRIES
                            and now - fault_since >= AUTO_WAIT_S and now >= next_try):
                        tries += 1
                        self._auto_reset_fault()
                        next_try = time.monotonic() + AUTO_RETRY_S
                        if tries == AUTO_MAX_TRIES:
                            log.warning("emergency mode: %d resets used; if the fault comes back the "
                                        "door stays in FAULT until someone checks it", tries)
            except Exception:
                log.exception("emergency mode check failed; continuing")
            time.sleep(0.5)

    def _reseat_latch(self, gpio):
        """Back the latch off a little, then close it again through the door's own engage_latch(),
        so its usual checks apply (it raises a fault if the flap switch does not confirm closed)."""
        try:
            import config                      # the door's config.py (latch angles)
            engaged, released = config.LATCH_ENGAGED_ANGLE, config.LATCH_RELEASED_ANGLE
            gpio.servo.angle = engaged + (released - engaged) * RESEAT_FRACTION
        except Exception:                      # no servo angles available: just drive it home again
            log.exception("could not back the latch off; closing it again only")

        def close_again():
            try:
                if self.door.state == LOCKED:  # if the door opened meanwhile, it relocks by itself
                    gpio.engage_latch()
                    log.info("latch reseated")
            except Exception:
                log.exception("reseating the latch failed")

        timer = threading.Timer(RESEAT_PAUSE_S, close_again)
        timer.daemon = True
        timer.start()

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
        if ev.type == "stray":                 # made by _warn_stray, not by the door
            msg.update(pet_id=ev.pet_id, direction="", result="stray", decision="alert",
                       confidence=round(float(ev.confidence), 3))
            jpeg = self._save_jpeg(event_id, ev.frame) if ev.frame is not None else None
            return msg, jpeg

        if ev.type == "blocked":               # made by _note_blocked, not by the door
            msg.update(pet_id=ev.pet_id, direction="", result="kept_indoors", decision="deny",
                       location="indoor", confidence=round(float(ev.confidence), 3))
            return msg, None

        msg.update(direction=ev.direction or "unknown", result=ev.result or "",
                   location=ev.location or "unknown", decision="unlock")
        jpeg = None
        if self._remote_at and ev.ts - self._remote_at < PET_MEMORY_S:
            msg.update(pet_id="remote-unlock", confidence=1.0)
        elif self._last_pet and ev.ts - self._last_pet[0] < PET_MEMORY_S:
            _, pet_id, confidence, frame = self._last_pet
            msg.update(pet_id=pet_id, confidence=round(float(confidence), 3))
            jpeg = self._save_jpeg(event_id, frame)
            self._remember_location(pet_id, ev)
            if _not_crossed(ev.result):
                # door.location is where the last animal to cross ended up, which may be another
                # pet. This pet did not cross, so report where this pet is.
                msg["location"] = self.pet_location.get(str(pet_id), "unknown")
        else:
            msg.update(pet_id="unknown")
        return msg, jpeg

    def _remember_location(self, pet_id, ev):
        """After a finished crossing, remember which side the pet is on (used by blocks())."""
        if _not_crossed(getattr(ev, "result", "")):
            return
        where = _side(getattr(ev, "location", ""), getattr(ev, "direction", ""))
        if where != "unknown" and self.pet_location.get(str(pet_id)) != where:
            self.pet_location[str(pet_id)] = where
            _write_json(LOCATION_FILE, self.pet_location)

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
                self._cloud = cloud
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
                if state["door_state"] != FAULT:
                    self._open_fault = None        # fault cleared: the next one gets sent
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
    bridge.watch_wildlife()
    bridge.watch_cameras()
    bridge.watch_timeouts()

    original_on_event = door.on_event

    def on_event(ev):
        original_on_event(ev)      # Thy's handler runs first, unchanged
        bridge.put(ev)

    door.on_event = on_event
    threading.Thread(target=bridge.run, name="petpass-cloud", daemon=True).start()
    threading.Thread(target=bridge.watch_link, name="petpass-emergency", daemon=True).start()
    log.info("cloud bridge started")
    return bridge
