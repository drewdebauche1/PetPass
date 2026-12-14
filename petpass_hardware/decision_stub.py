"""
decision_stub.py — now wired to the real pet-recognition model from Drew's
ML repo (see ml/recognizer.py), instead of only ever returning "unknown".

Implements the access-decision rules from MS2 Section 10.3, in the same
order the real decision_engine always used:

    1. Active hardware fault         -> "deny_fault"   (handled by the state
                                          machine itself, not here)
    2. Global Lock is on             -> "deny_global_lock"
    3. A valid, unexpired temporary
       unlock is pending             -> "unlock"
    4. Recognition result "unknown"  -> "deny_unknown"
    5. Pet's access is Disabled      -> "deny_disabled"
    6. Otherwise                     -> "unlock"

classify_frame() now calls the real MobileNetV3 + logistic-regression model
on a captured camera frame. If the model files or torch aren't available for
any reason, it safely falls back to "unknown" for every frame - exactly like
the original stub - rather than crashing or accidentally unlocking anyone.

Known limitation (see the ML repo's own README): the model was evaluated on
manually cropped head photos, not whole frames, and there is no automatic
pet-detection step yet. classify_frame() currently classifies the *whole*
camera frame (no crop), which will likely be less accurate than the
documented ~95% until a detector is added.
"""

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("petpass.decision_stub")

_ML_DIR = Path(__file__).resolve().parent / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

try:
    from recognizer import PetRecognizer
except Exception as exc:  # pragma: no cover - missing torch/model files, etc.
    PetRecognizer = None
    _recognizer_import_error = exc
else:
    _recognizer_import_error = None


@dataclass
class Pet:
    pet_id: str
    name: str
    access: str = "enabled"  # "enabled" | "disabled"


class DecisionEngine:
    def __init__(self):
        self.pets = {}          # pet_id -> Pet
        self.global_lock = False
        self._temp_unlock_expires_at = None

        self.recognizer = None
        if PetRecognizer is not None:
            try:
                self.recognizer = PetRecognizer(model_dir=_ML_DIR)
                log.info("Loaded pet recognition model (version=%s)",
                         self.recognizer.metadata.get("model_version"))
            except Exception:
                log.exception(
                    "Could not load the pet recognition model from %s; "
                    "falling back to 'unknown' for every frame.", _ML_DIR
                )
        else:
            log.warning(
                "Pet recognition model unavailable (%s); falling back to "
                "'unknown' for every frame.", _recognizer_import_error
            )

    def register_pet(self, pet_id: str, name: str, access: str = "enabled"):
        self.pets[pet_id] = Pet(pet_id, name, access)

    def _pet_by_name(self, name: str):
        return next((p for p in self.pets.values() if p.name == name), None)

    def set_global_lock(self, on: bool):
        self.global_lock = on
        log.info("Global Lock %s", "ON" if on else "OFF")

    def request_test_unlock(self, duration_s: float = 10.0):
        """
        Manual stand-in for 'the owner approved a temporary unlock' (Section
        9.4's temp_unlock / approve_review direct methods), handy for
        testing the latch/sensor/state-machine chain without needing a real
        animal to walk up to the camera.
        """
        self._temp_unlock_expires_at = time.monotonic() + duration_s
        log.info("Test unlock armed for %.0f s", duration_s)

    def classify_frame(self, frame=None):
        """
        Returns (pet_id, confidence) for a recognized, registered pet, or
        (None, 0.0) if the frame is unrecognized, the animal isn't on the
        allowlist, or the model isn't available.
        """
        if self._temp_unlock_expires_at and time.monotonic() < self._temp_unlock_expires_at:
            any_enabled = next((p for p in self.pets.values() if p.access == "enabled"), None)
            if any_enabled:
                return any_enabled.pet_id, 0.99

        if frame is None or self.recognizer is None:
            return None, 0.0

        start = time.monotonic()
        result = self.recognizer.recognize_frame(frame)
        elapsed_ms = (time.monotonic() - start) * 1000
        label = result["prediction"]
        confidence = result["scores"].get(label, 0.0)

        if not result["identity_allows_access"]:
            log.info("Recognition: %s (reason=%s, took %.0f ms) - access denied by model",
                      label, result["reason"], elapsed_ms)
            return None, confidence

        pet = self._pet_by_name(label)
        if pet is None:
            log.warning("Model recognized '%s' but no matching pet is registered on this door", label)
            return None, confidence

        log.info("Recognition: %s (confidence=%.2f, took %.0f ms) - access granted",
                  label, confidence, elapsed_ms)
        return pet.pet_id, confidence

    def decide(self, frame=None) -> str:
        if self.global_lock:
            return "deny_global_lock"

        pet_id, confidence = self.classify_frame(frame)
        if pet_id is None:
            return "deny_unknown"

        pet = self.pets.get(pet_id)
        if pet is None or pet.access == "disabled":
            return "deny_disabled"

        return "unlock"
