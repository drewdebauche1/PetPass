"""
door_state_machine.py — the LOCKED / UNLOCKED / PASSAGE / WAIT_CLOSE / FAULT
machine from PetPass-MS2 Section 10.4, plus the direction detector from
Section 10.5.

This module has NO gpiozero import and touches no hardware. It only sees
the small dict that gpio_io.GpioIO.read() returns, and it only ever tells
its caller "release the latch" / "engage the latch" — never a pin number.
That split is what makes test_door_state_machine.py possible without a Pi.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import config

log = logging.getLogger("petpass.door_state_machine")

# ---- states (Section 10.4) -------------------------------------------------
LOCKED = "LOCKED"
UNLOCKED = "UNLOCKED"
PASSAGE = "PASSAGE"
WAIT_CLOSE = "WAIT_CLOSE"
FAULT = "FAULT"


@dataclass
class DoorEvent:
    """Mirrors the pet_crossing fields from MS2 Section 9.3 so this plugs
    straight into whatever event_store / cloud_client code your teammate
    writes — this module just hands these objects to an on_event callback."""

    type: str  # "pet_crossing" | "fault"
    direction: Optional[str] = None       # "entry" | "exit" | "unknown"
    result: Optional[str] = None          # "confirmed" | "ambiguous" | "retreat"
    location: Optional[str] = None        # "indoor" | "outdoor" | "unknown"
    code: Optional[str] = None            # fault code, for type == "fault"
    ts: float = field(default_factory=time.time)


class PassageTracker:
    """Implements the entry/exit/retreat/ambiguous rules from Section 10.5."""

    ENTRY_PATTERN = [(True, False), (True, True), (False, True)]
    EXIT_PATTERN = [(False, True), (True, True), (True, False)]

    def __init__(self):
        self.reset()

    def reset(self):
        self._path = []        # distinct (outer_blocked, inner_blocked) states, in order
        self._start_time = None

    def update(self, outer_blocked: bool, inner_blocked: bool):
        state = (outer_blocked, inner_blocked)
        now = time.monotonic()
        if not self._path or self._path[-1] != state:
            self._path.append(state)
            if self._start_time is None and state != (False, False):
                self._start_time = now

    def timed_out(self) -> bool:
        if self._start_time is None:
            return False
        return (time.monotonic() - self._start_time) > config.DIRECTION_WINDOW_S

    def classify(self) -> str:
        """
        Call this once both beams have returned to clear (or on timeout).
        Returns "entry", "exit", "retreat", or "ambiguous".
        """
        # Drop the trailing (False, False) if present — we only pattern-match
        # the part of the path between "left idle" and "back to idle".
        path = [s for s in self._path if s != (False, False)]

        if self.timed_out():
            return "ambiguous"

        if path == self.ENTRY_PATTERN:
            return "entry"
        if path == self.EXIT_PATTERN:
            return "exit"
        if len(path) == 1:
            # one beam was blocked and cleared again without the other ever
            # being blocked — a retreat, not a crossing (Section 10.5.3).
            return "retreat"
        return "ambiguous"


class DoorStateMachine:
    def __init__(self, gpio, on_event: Optional[Callable[[DoorEvent], None]] = None):
        self.gpio = gpio
        self.on_event = on_event or (lambda ev: log.info("event: %s", ev))
        self.state = LOCKED
        self._unlocked_at = None
        self._wait_close_since = None
        self._wait_close_started = None
        self._fault_code = None
        self.location = "unknown"  # Indoor / Outdoor / Unknown, per Section 10 location tracking
        self.tracker = PassageTracker()

    # ---- the public entry point, call this once per loop tick ------------
    def tick(self, decision: Optional[str] = None):
        """
        decision, when given, is one of the access-decision strings from
        Section 10.3: "unlock", "deny_unknown", "deny_disabled",
        "deny_global_lock", "deny_fault". Pass None when there is nothing
        new to decide on this tick (most ticks).
        """
        snapshot = self.gpio.read()

        try:
            self.gpio.poll_faults(snapshot)
        except Exception as exc:  # gpio_io.HardwareFault
            if self.state != FAULT:
                log.warning("Hardware fault: %s", exc)
            self._enter_fault(getattr(exc, "code", "UNKNOWN_FAULT"))
            return self.state

        if self.state == FAULT:
            self._handle_fault_state(snapshot)
            return self.state

        if self.state == LOCKED:
            self._handle_locked(decision)
        elif self.state == UNLOCKED:
            self._handle_unlocked(snapshot)
        elif self.state == PASSAGE:
            self._handle_passage(snapshot)
        elif self.state == WAIT_CLOSE:
            self._handle_wait_close(snapshot)

        return self.state

    # ---- per-state handlers -------------------------------------------
    def _handle_locked(self, decision):
        if decision == "unlock":
            self.gpio.release_latch()
            self.state = UNLOCKED
            self._unlocked_at = time.monotonic()
            self.tracker.reset()
            log.info("LOCKED -> UNLOCKED")

    def _handle_unlocked(self, snapshot):
        if snapshot["outer_blocked"] or snapshot["inner_blocked"]:
            self.tracker.update(snapshot["outer_blocked"], snapshot["inner_blocked"])
            self.state = PASSAGE
            log.info("UNLOCKED -> PASSAGE")
            return
        if (time.monotonic() - self._unlocked_at) > config.PASSAGE_TIMEOUT_S:
            log.info("UNLOCKED -> WAIT_CLOSE (10 s timeout, no passage)")
            self._enter_wait_close()

    def _handle_passage(self, snapshot):
        self.tracker.update(snapshot["outer_blocked"], snapshot["inner_blocked"])
        if snapshot["both_beams_clear"]:
            result = self.tracker.classify()
            self._emit_crossing(result)
            log.info("PASSAGE -> WAIT_CLOSE (%s)", result)
            self._enter_wait_close()
        elif self.tracker.timed_out():
            self._emit_crossing("ambiguous")
            self._enter_wait_close()

    def _handle_wait_close(self, snapshot):
        # FIX (MS4): E3 says the latch engages only when the flap is closed AND both beams
        # are clear. The old code checked the beams only, so the latch could be driven
        # into a flap that was still swinging, which then raised SWITCH_FAULT. The flap
        # gets up to FLAP_CLOSE_WAIT_S to swing shut; after that the latch is engaged
        # anyway and the normal SWITCH_FAULT check reports a flap that never closed.
        flap_ok = snapshot.get("flap_closed", True) or (
            self._wait_close_started is not None
            and time.monotonic() - self._wait_close_started > config.FLAP_CLOSE_WAIT_S)
        if snapshot["both_beams_clear"] and flap_ok:
            if self._wait_close_since is None:
                self._wait_close_since = time.monotonic()
            elif (time.monotonic() - self._wait_close_since) >= config.RELOCK_HOLD_S:
                self.gpio.engage_latch()
                self.state = LOCKED
                self._wait_close_since = None
                log.info("WAIT_CLOSE -> LOCKED")
        else:
            self._wait_close_since = None  # a beam re-blocked; keep waiting

    def _handle_fault_state(self, snapshot):
        # Leave FAULT only when the hazard is actually gone AND an operator
        # has acknowledged it (never automatically — Section 10.4).
        # FIX (MS4): a fault raised while the door was open (e.g. BEAM_STUCK during a
        # passage) used to leave the latch released for as long as the fault lasted, so
        # any animal could push in. Re-engage it as soon as it is safe: beams clear and
        # flap closed. The door stays in FAULT until the owner resets it.
        latch_open = getattr(self.gpio, "_latch_engaged", getattr(self.gpio, "latch_engaged", True)) is False
        if latch_open and snapshot["both_beams_clear"] and snapshot.get("flap_closed", False):
            log.warning("FAULT: doorway clear, re-engaging the latch")
            self.gpio.engage_latch()
        if snapshot["both_beams_clear"] and self._fault_cleared_by_owner:
            self.gpio.engage_latch()
            self.state = LOCKED
            self._fault_code = None
            log.info("FAULT -> LOCKED (owner reset)")

    # ---- helpers ---------------------------------------------------------
    _fault_cleared_by_owner = False  # set True by acknowledge_fault(), below

    def acknowledge_fault(self):
        """Call this from your web-app / CLI 'reset' action."""
        self._fault_cleared_by_owner = True

    def _enter_fault(self, code):
        # FIX (MS4): the fault is raised again on every tick while it lasts. Log and send
        # the event only when it starts (or the code changes); before, ~20 lines a second
        # filled the system log and pushed older entries out.
        new = self.state != FAULT or self._fault_code != code
        if new:
            log.warning("-> FAULT (%s)", code)
        self.state = FAULT
        self._fault_code = code
        self._fault_cleared_by_owner = False
        if new:
            self.on_event(DoorEvent(type="fault", code=code))

    def _enter_wait_close(self):
        self.state = WAIT_CLOSE
        self._wait_close_since = None
        self._wait_close_started = time.monotonic()

    def _emit_crossing(self, result: str):
        direction = None
        if result in ("entry", "exit"):
            direction = result
            self.location = "indoor" if result == "entry" else "outdoor"
        elif result == "ambiguous":
            self.location = "unknown"
        # "retreat": location is unchanged, per Section 10.5.3.
        self.on_event(DoorEvent(type="pet_crossing", direction=direction, result=result, location=self.location))
