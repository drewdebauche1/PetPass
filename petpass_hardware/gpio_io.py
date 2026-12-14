"""
gpio_io.py — everything that touches a physical pin.

This is the only module that imports gpiozero. Every other module talks to
the GpioIO class below, never to a Pin object directly. That split is what
lets door_state_machine.py be unit-tested without any hardware at all (see
test_door_state_machine.py), and it matches the "gpio_io" module boundary
from the team's own MS2 design (Section 10.1).

Debounce: every digital input is read through gpiozero's own debounce
support (bounce_time), set to config.DEBOUNCE_S, so a 30 ms glitch never
reaches the rest of the program.
"""

import logging
import time

from gpiozero import DigitalInputDevice, AngularServo
from gpiozero.pins.mock import MockFactory, MockPWMPin
from gpiozero import Device

import config

log = logging.getLogger("petpass.gpio_io")


class HardwareFault(Exception):
    """Raised with one of the fault codes from MS2 Section 9.2."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code  # BEAM_STUCK | SWITCH_FAULT | SERVO_FAULT
        super().__init__(f"{code}: {detail}" if detail else code)


class GpioIO:
    """
    Thin wrapper around the four physical signals: two beams, one closed
    switch, one servo. Call `read()` every loop tick and `poll_faults()`
    right after it; call `release_latch()` / `engage_latch()` when the
    state machine decides to move the servo.
    """

    def __init__(self, simulate: bool = False):
        if simulate:
            # Lets you run and test this on a laptop with no Pi attached,
            # and is the same mechanism the team's QA plan (Section 12.5)
            # uses: "GPIO handling is tested with gpiozero's mock pins."
            Device.pin_factory = MockFactory(pin_class=MockPWMPin)
            log.warning("GpioIO running in SIMULATE mode — no real hardware is touched.")

        self.outer_beam = DigitalInputDevice(
            config.OUTER_BEAM_PIN, pull_up=True, bounce_time=config.DEBOUNCE_S
        )
        self.inner_beam = DigitalInputDevice(
            config.INNER_BEAM_PIN, pull_up=True, bounce_time=config.DEBOUNCE_S
        )
        self.flap_switch = DigitalInputDevice(
            config.FLAP_SWITCH_PIN, pull_up=True, bounce_time=config.DEBOUNCE_S
        )
        self.servo = AngularServo(
            config.SERVO_PIN,
            min_angle=-90,
            max_angle=90,
            min_pulse_width=config.SERVO_MIN_PULSE_S,
            max_pulse_width=config.SERVO_MAX_PULSE_S,
        )

        self._latch_engaged = True
        self._outer_blocked_since = None
        self._inner_blocked_since = None
        self._servo_move_started = None
        self._servo_move_target_engaged = None
        self._awaiting_close_confirm = False

        self.engage_latch()  # start in the safe (locked) position on boot

    # ---- reading sensors ---------------------------------------------
    def read(self):
        """Return a small snapshot of the current sensor state."""
        now = time.monotonic()
        # DigitalInputDevice(pull_up=True).value is already gpiozero's
        # "active" reading: 1 when the physical pin is pulled LOW (beam
        # blocked / switch closed), 0 when it floats HIGH (clear / open).
        # So these are used directly, with no extra "not".
        outer_blocked = bool(self.outer_beam.value)
        inner_blocked = bool(self.inner_beam.value)
        flap_closed = bool(self.flap_switch.value)

        if outer_blocked:
            if self._outer_blocked_since is None:
                self._outer_blocked_since = now
        else:
            self._outer_blocked_since = None

        if inner_blocked:
            if self._inner_blocked_since is None:
                self._inner_blocked_since = now
        else:
            self._inner_blocked_since = None

        # No position feedback exists in this BOM (see Section 4.2's note on
        # the servo), so we approximate "arrived" with a fixed settle time
        # instead of ever calling confirm_servo_arrived() from outside. Once
        # settled, stop actively driving the servo (detach): lgpio's servo
        # pulses are software-timed and the library's own docs warn this
        # causes fidgeting if held continuously. Releasing the signal once
        # the latch has arrived stops that jitter - the servo's own gearing
        # holds the latch position fine without power. Setting .angle again
        # later (release_latch/engage_latch) automatically re-enables the
        # signal, no extra code needed there.
        if self._servo_move_started is not None and (now - self._servo_move_started) > config.SERVO_SETTLE_S:
            self._servo_move_started = None
            self.servo.detach()

        # The flap switch gives us real confirmation for the CLOSED
        # direction: once it reads closed, any pending "did the door
        # actually shut" check is satisfied. See poll_faults() for what
        # happens if it never does.
        if flap_closed:
            self._awaiting_close_confirm = False

        return {
            "outer_blocked": outer_blocked,
            "inner_blocked": inner_blocked,
            "flap_closed": flap_closed,
            "both_beams_clear": (not outer_blocked) and (not inner_blocked),
        }

    def poll_faults(self, snapshot):
        """
        Raise HardwareFault if a sensor looks broken. Called once per loop
        tick, right after read(). Matches the fault definitions in MS2
        Section 9.2 — in particular, a stuck beam is NEVER treated as clear.
        """
        now = time.monotonic()
        if self._outer_blocked_since and (now - self._outer_blocked_since) > config.BEAM_STUCK_S:
            raise HardwareFault("BEAM_STUCK", "outer beam blocked too long")
        if self._inner_blocked_since and (now - self._inner_blocked_since) > config.BEAM_STUCK_S:
            raise HardwareFault("BEAM_STUCK", "inner beam blocked too long")

        if snapshot["flap_closed"] and (snapshot["outer_blocked"] or snapshot["inner_blocked"]):
            raise HardwareFault("SWITCH_FAULT", "switch reports closed while a beam is blocked")

        # We commanded the latch closed, gave the servo its settle time to
        # get there, and the flap switch STILL never confirmed it actually
        # seated shut. That's a real obstruction/jam, not a software bug -
        # don't let the state machine silently call this "LOCKED".
        if self._awaiting_close_confirm and self._servo_move_started is None and not snapshot["flap_closed"]:
            raise HardwareFault("SWITCH_FAULT", "commanded closed but the flap switch never confirmed it seated shut")

        if self._servo_move_started is not None:
            elapsed = now - self._servo_move_started
            if elapsed > config.SERVO_MOVE_TIMEOUT_S:
                raise HardwareFault("SERVO_FAULT", "latch did not reach commanded position in time")

    # ---- driving the servo --------------------------------------------
    def release_latch(self):
        if not self._latch_engaged:
            return
        log.info("Releasing latch")
        self.servo.angle = config.LATCH_RELEASED_ANGLE
        self._latch_engaged = False
        self._servo_move_started = time.monotonic()
        self._servo_move_target_engaged = False
        self._awaiting_close_confirm = False

    def engage_latch(self):
        log.info("Engaging latch")
        self.servo.angle = config.LATCH_ENGAGED_ANGLE
        self._latch_engaged = True
        self._servo_move_started = time.monotonic()
        self._servo_move_target_engaged = True
        self._awaiting_close_confirm = True

    def confirm_servo_arrived(self):
        """
        Not called anywhere yet. read() currently clears the move timer on
        a fixed settle delay (config.SERVO_SETTLE_S) because this BOM has
        no latch-position feedback for the OPEN direction. (The CLOSED
        direction now has real confirmation via the flap switch - see
        _awaiting_close_confirm above.) If you ever add open-position
        feedback too (a second limit switch, for example), call this
        method from wherever you read it instead of relying on the fixed
        delay.
        """
        self._servo_move_started = None

    def close(self):
        self.servo.close()
        self.outer_beam.close()
        self.inner_beam.close()
        self.flap_switch.close()
