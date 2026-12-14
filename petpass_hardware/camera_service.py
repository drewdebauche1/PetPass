"""
camera_service.py — motion trigger and frame capture for the two USB
cameras, per MS2 Section 10.2 step 1 ("Trigger: camera_service detects
motion in one camera's view by frame differencing and marks that side as
the approach side").

poll() now returns both the approach side AND the frame that triggered the
motion, so the pet-recognition model (see decision_stub.py and
ml/recognizer.py) has something to classify. Recognition itself still
happens in decision_stub.py — this module only decides *when* something is
worth looking at and hands over the matching frame.

Requires: pip install opencv-python-headless
"""

import logging
import time

import cv2

log = logging.getLogger("petpass.camera_service")


class CameraService:
    def __init__(self, outer_index="/dev/video0", inner_index="/dev/video2", motion_threshold: float = 8.0):
        self.motion_threshold = motion_threshold
        self.outer_cap = cv2.VideoCapture(outer_index)
        self.inner_cap = cv2.VideoCapture(inner_index)
        for cap, name in ((self.outer_cap, "outer"), (self.inner_cap, "inner")):
            if not cap.isOpened():
                log.warning("%s camera did not open (index may be wrong, or it's unplugged)", name)
        self._last_gray = {"outer": None, "inner": None}

    def _motion_on(self, cap, key):
        """Returns (moved: bool, frame_or_None)."""
        ok, frame = cap.read()
        if not ok:
            return False, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        moved = False
        if self._last_gray[key] is not None:
            diff = cv2.absdiff(self._last_gray[key], gray)
            moved = diff.mean() > self.motion_threshold
        self._last_gray[key] = gray
        return moved, frame

    def poll(self):
        """Returns (side, frame): side is 'outer', 'inner', or None; frame
        is the BGR image that triggered the motion, or None."""
        # Read BOTH cameras on every poll, so a busy outer camera can't starve
        # the inner one (and its buffer never fills with stale frames).
        # If both see motion, take turns so neither side blocks the other.
        out_moved, out_frame = self._motion_on(self.outer_cap, "outer")
        in_moved, in_frame = self._motion_on(self.inner_cap, "inner")
        if out_moved and in_moved:
            self._inner_turn = not getattr(self, "_inner_turn", False)
            return ("inner", in_frame) if self._inner_turn else ("outer", out_frame)
        if out_moved:
            return "outer", out_frame
        if in_moved:
            return "inner", in_frame
        return None, None

    def close(self):
        self.outer_cap.release()
        self.inner_cap.release()


if __name__ == "__main__":
    # Quick manual check: `python3 camera_service.py` and wave at each camera.
    logging.basicConfig(level=logging.INFO)
    svc = CameraService()
    try:
        while True:
            side, _frame = svc.poll()
            if side:
                print(f"motion: {side}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        svc.close()
