"""
test_door_state_machine.py — unit tests for the state machine with NO
hardware and NO gpiozero import at all, using a small fake in place of
GpioIO. This is the same idea as the team's own QA plan (MS2 Section
12.5): "GPIO handling is tested with gpiozero's mock pins and then with a
surrogate object in the beam paths" — this file is that surrogate.

Run with:  python3 -m pytest test_door_state_machine.py -v
      or:  python3 test_door_state_machine.py
"""

import time
import unittest

from door_state_machine import DoorStateMachine, LOCKED, UNLOCKED, PASSAGE, WAIT_CLOSE


class FakeGpio:
    """Minimal stand-in for gpio_io.GpioIO, driven directly by the test."""

    def __init__(self):
        self.outer_blocked = False
        self.inner_blocked = False
        self.flap_closed = True
        self.latch_engaged = True

    def read(self):
        return {
            "outer_blocked": self.outer_blocked,
            "inner_blocked": self.inner_blocked,
            "flap_closed": self.flap_closed,
            "both_beams_clear": not self.outer_blocked and not self.inner_blocked,
        }

    def poll_faults(self, snapshot):
        pass  # the happy-path tests below never raise a fault

    def release_latch(self):
        self.latch_engaged = False

    def engage_latch(self):
        self.latch_engaged = True


class DoorStateMachineTests(unittest.TestCase):
    def setUp(self):
        self.gpio = FakeGpio()
        self.events = []
        self.door = DoorStateMachine(self.gpio, on_event=self.events.append)

    def _tick(self, decision=None):
        return self.door.tick(decision)

    def _settle_to_locked(self, timeout_s=2.0):
        # flap closed + beams clear must hold for RELOCK_HOLD_S (0.5 s)
        # before the state machine relocks — keep ticking until it does.
        deadline = time.monotonic() + timeout_s
        while self.door.state != LOCKED and time.monotonic() < deadline:
            self._tick()
            time.sleep(0.1)

    def test_full_entry_sequence_locks_and_marks_indoor(self):
        self.assertEqual(self._tick("unlock"), UNLOCKED)

        self.gpio.outer_blocked = True
        self.assertEqual(self._tick(), PASSAGE)

        self.gpio.inner_blocked = True  # both blocked
        self._tick()

        self.gpio.outer_blocked = False  # only inner blocked
        self._tick()

        self.gpio.inner_blocked = False  # both clear -> classify as "entry"
        self.assertEqual(self._tick(), WAIT_CLOSE)

        self._settle_to_locked()
        self.assertEqual(self.door.state, LOCKED)
        self.assertEqual(self.door.location, "indoor")

        crossing_events = [e for e in self.events if e.type == "pet_crossing"]
        self.assertEqual(crossing_events[-1].result, "entry")

    def test_retreat_does_not_change_location(self):
        self.door.location = "outdoor"  # pretend we already know where the pet is
        self._tick("unlock")

        self.gpio.outer_blocked = True
        self._tick()
        self.gpio.outer_blocked = False  # cleared again without inner ever blocking
        self._tick()

        crossing_events = [e for e in self.events if e.type == "pet_crossing"]
        self.assertEqual(crossing_events[-1].result, "retreat")
        self.assertEqual(self.door.location, "outdoor")  # unchanged

    def test_denied_decision_keeps_door_locked(self):
        self.assertEqual(self._tick("deny_unknown"), LOCKED)
        self.assertTrue(self.gpio.latch_engaged)


if __name__ == "__main__":
    unittest.main()
