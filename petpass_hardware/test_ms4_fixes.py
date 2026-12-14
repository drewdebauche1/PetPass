"""Tests for the MS4 fixes (run: python3 test_ms4_fixes.py). No hardware needed."""
import time, unittest
import config
from door_state_machine import DoorStateMachine, LOCKED, UNLOCKED, PASSAGE, WAIT_CLOSE, FAULT
from test_door_state_machine import FakeGpio


class Fault(Exception):
    def __init__(self, code): self.code = code


class FaultyGpio(FakeGpio):
    fault = None
    def poll_faults(self, snapshot):
        if self.fault: raise Fault(self.fault)


class Ms4Fixes(unittest.TestCase):
    def setUp(self):
        self.gpio = FaultyGpio(); self.events = []
        self.door = DoorStateMachine(self.gpio, on_event=self.events.append)

    def run_for(self, s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            self.door.tick(); time.sleep(0.05)

    def cross_with_flap_open(self):
        self.door.tick("unlock"); self.gpio.flap_closed = False
        for o, i in ((True, False), (True, True), (False, True), (False, False)):
            self.gpio.outer_blocked, self.gpio.inner_blocked = o, i; self.door.tick()
        self.assertEqual(self.door.state, WAIT_CLOSE)

    def test_latch_waits_for_flap_to_close(self):
        self.cross_with_flap_open()
        self.run_for(1.0)                          # beams clear, flap still open
        self.assertEqual(self.door.state, WAIT_CLOSE)
        self.assertFalse(self.gpio.latch_engaged)
        self.gpio.flap_closed = True
        self.run_for(0.8)
        self.assertEqual(self.door.state, LOCKED)
        self.assertTrue(self.gpio.latch_engaged)

    def test_latch_engages_after_flap_wait_limit(self):
        old = config.FLAP_CLOSE_WAIT_S; config.FLAP_CLOSE_WAIT_S = 0.5
        try:
            self.cross_with_flap_open()
            self.run_for(1.5)
            self.assertEqual(self.door.state, LOCKED)   # engaged anyway; gpio_io then reports SWITCH_FAULT
        finally:
            config.FLAP_CLOSE_WAIT_S = old

    def test_fault_while_open_relocks_when_clear(self):
        self.door.tick("unlock"); self.assertFalse(self.gpio.latch_engaged)
        self.gpio.fault = "BEAM_STUCK"; self.gpio.outer_blocked = True
        self.door.tick(); self.assertEqual(self.door.state, FAULT)
        self.gpio.fault = None; self.gpio.outer_blocked = False; self.gpio.flap_closed = True
        self.door.tick()
        self.assertEqual(self.door.state, FAULT)       # still needs the owner's reset
        self.assertTrue(self.gpio.latch_engaged)       # but no longer unlocked

    def test_fault_event_sent_once(self):
        self.gpio.fault = "SWITCH_FAULT"
        for _ in range(40): self.door.tick()
        self.assertEqual(sum(e.type == "fault" for e in self.events), 1)


if __name__ == "__main__":
    unittest.main()
