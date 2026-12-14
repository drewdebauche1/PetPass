"""
main.py — the event loop that ties gpio_io, door_state_machine, decision_stub
and (optionally) camera_service together, and feeds the systemd watchdog.

Run it directly for development:

    python3 main.py --simulate          # no Pi / no wiring needed at all
    python3 main.py                     # on the real Pi, real sensors
    python3 main.py --with-camera       # also poll the two USB cameras and
                                          # run real pet recognition

In production it runs under systemd (see petpass-door.service) so that a
crash or a hang gets it restarted automatically — see the watchdog section
of the write-up for what that buys you and why it matters for an unattended
IoT device.
"""

import argparse
import logging
import signal
import sys
import time

import config
from gpio_io import GpioIO
from door_state_machine import DoorStateMachine, DoorEvent
from decision_stub import DecisionEngine

try:
    import sdnotify
    _notifier = sdnotify.SystemdNotifier()
except ImportError:  # fine when running outside systemd, e.g. on your laptop
    _notifier = None

log = logging.getLogger("petpass.main")

_running = True

# The pets the model knows how to recognize by name (from ml/model.json's
# allowed_pet_labels). Each one is registered here so classify_frame() can
# match a recognized name back to an access-controlled pet record.
_KNOWN_PETS = ("Benny", "Emma", "Milo", "Murphy")


def _model_pets():
    """FIX (MS4): register every pet in ml/model.json (allowed_pet_labels), so a pet added
    with fast_enroll.py is let in without editing this file. Falls back to _KNOWN_PETS."""
    try:
        import json, os
        meta = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml", "model.json")))
        pets = tuple(meta.get("allowed_pet_labels") or ())
        return pets or _KNOWN_PETS
    except Exception:
        return _KNOWN_PETS


def _handle_signal(signum, _frame):
    global _running
    log.info("Received signal %s, shutting down", signum)
    _running = False


def handle_event(ev: DoorEvent):
    """
    This is where Eduardo's event_store / cloud_client code eventually takes
    over (MS2 Section 10.1). For now it just logs — one line per event is
    enough to see the whole system working end to end during bring-up.
    """
    log.info("EVENT: %s", ev)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true",
                         help="Use gpiozero's MockFactory instead of real GPIO pins.")
    parser.add_argument("--with-camera", action="store_true",
                         help="Also poll the two USB cameras for motion and run pet recognition "
                              "(requires opencv, torch, and the files in ml/).")
    parser.add_argument("--auto-test-unlock", type=float, default=None, metavar="SECONDS",
                         help="Immediately arm a test unlock for SECONDS, to smoke-test the "
                              "full chain with no camera, no ML model, and no button.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    gpio = GpioIO(simulate=args.simulate)
    decisions = DecisionEngine()
    for name in _model_pets():
        decisions.register_pet(name, name, access="enabled")
    door = DoorStateMachine(gpio, on_event=handle_event)

    # --- PetPass cloud (Eduardo): added lines only, no door logic changed. ---
    # Sends events/status to Azure and takes commands from the web page,
    # using the existing controls (set_global_lock, request_test_unlock,
    # acknowledge_fault). If it fails, the door keeps running offline.
    try:
        import os
        sys.path.insert(0, os.path.expanduser("~/petpass/edge"))
        from door_bridge import start_cloud_bridge
        start_cloud_bridge(door, decisions)
    except Exception:
        log.exception("Cloud link not started; door control continues offline")
    # --- end PetPass cloud ---

    camera = None
    if args.with_camera:
        from camera_service import CameraService
        camera = CameraService()

    if args.auto_test_unlock:
        decisions.request_test_unlock(args.auto_test_unlock)

    if _notifier:
        _notifier.notify("READY=1")
    last_ping = 0.0
    last_classify = 0.0

    log.info("PetPass door control running (state=%s). Ctrl-C to stop.", door.state)

    try:
        while _running:
            now = time.monotonic()
            decision = None

            # Read the cameras on every tick, even while the door is open, so
            # their buffers never hold stale frames from before an unlock.
            # Frames are only acted on while LOCKED, exactly as before.
            approach, frame = (None, None)
            if camera:
                approach, frame = camera.poll()

            if door.state == "LOCKED":

                if frame is not None and (now - last_classify) < config.CLASSIFY_INTERVAL_S:
                    # Don't run the (comparatively slow) model on every
                    # 20 Hz tick while a pet lingers in frame.
                    frame = None
                elif frame is not None:
                    last_classify = now

                # Even with no camera, check the decision engine every tick
                # so an armed test unlock (or a real recognition) is acted
                # on promptly.
                result = decisions.decide(frame)
                if result == "unlock":
                    decision = "unlock"
                elif approach is not None and frame is not None:
                    # FIX (MS4): log only frames that were actually classified (twice a
                    # second at most), not every 50 ms tick while something moves.
                    log.info("Approach on %s side, decision=%s", approach, result)

            door.tick(decision)

            if _notifier and (now - last_ping) >= config.WATCHDOG_PING_S:
                _notifier.notify("WATCHDOG=1")
                last_ping = now

            time.sleep(0.05)  # ~20 Hz; plenty fast for 30 ms debounce and an 8 s window
    finally:
        if camera:
            camera.close()
        gpio.close()
        log.info("Shut down cleanly.")


if __name__ == "__main__":
    main()
