"""Stand-in for the real latch so the cloud link can be tested. It moves nothing.

The real latch module must provide the same two methods:
  handle(name, payload) -> (ok: bool, lock_state: str, reason: str)
  state() -> {"lock": "locked"|"unlocked", "flap": "closed"|"open", "global_lock": bool}
"""
import time

class FakeLatch:
    def __init__(self):
        self.lock = "locked"
        self.flap = "closed"
        self.global_lock = False
        self.relock_at = 0.0
        self.pet_access = {}          # pet_id -> "indoor_only" | "outdoor_allowed"

    def handle(self, name, payload):
        if name == "lock":
            self.lock, self.relock_at = "locked", 0.0
        elif name == "unlockTemporary":
            if self.global_lock:
                return False, self.lock, "global lock is on"
            seconds = min(int(payload.get("seconds", 10)), 10)   # never more than 10 s
            self.lock, self.relock_at = "unlocked", time.time() + seconds
        elif name == "setGlobalLock":
            self.global_lock = bool(payload.get("on"))
            if self.global_lock:
                self.lock, self.relock_at = "locked", 0.0
        elif name == "reseatLatch":
            if self.lock != "locked":
                return False, self.lock, "the door is open"
        elif name == "setPetAccess":
            wanted = payload.get("pets")           # several pets, or one as pet_id + access
            if not isinstance(wanted, dict):
                wanted = {payload.get("pet_id"): payload.get("access")}
            self.pet_access.update({str(k): v for k, v in wanted.items() if k})
        return True, self.lock, ""

    def state(self):
        if self.relock_at and time.time() >= self.relock_at:   # temporary unlock ran out
            self.lock, self.relock_at = "locked", 0.0
        return {"lock": self.lock, "flap": self.flap, "global_lock": self.global_lock}