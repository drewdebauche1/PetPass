"""
config.py — single source of truth for pin numbers and timing constants.

Per the team's MS2 style sheet ("Pin numbers are defined once in a config
file"), nothing else in this package should hard-code a GPIO number or a
timing value. Change it here and it is changed everywhere.

Pin assignments match PetPass-MS2 Section 9.2 (BCM numbering, as used by
gpiozero). Physical header pin numbers are given in comments for when you
are looking at the board instead of the code.
"""

# --- GPIO pin assignments (BCM numbering) ---------------------------------
OUTER_BEAM_PIN = 17   # physical pin 11 — outer (outdoor-side) break-beam receiver
INNER_BEAM_PIN = 27   # physical pin 13 — inner (indoor-side) break-beam receiver
FLAP_SWITCH_PIN = 22  # physical pin 15 — flap-closed roller switch
SERVO_PIN = 18        # physical pin 12 — servo signal (hardware-PWM-capable pin)
# Ground reference for all of the above: physical pin 6 (GND)

# --- Signal polarity (from MS2 Section 9.2) -------------------------------
# Beams and switch are wired as active-low with an internal pull-up:
#   beam LOW  = beam blocked      beam HIGH = beam clear
#   switch LOW = flap closed      switch HIGH = flap open

# --- Timing constants (seconds unless noted) ------------------------------
DEBOUNCE_S = 0.030          # 30 ms software debounce on every digital input
PASSAGE_TIMEOUT_S = 10.0    # UNLOCKED -> WAIT_CLOSE if no beam breaks in time
DIRECTION_WINDOW_S = 8.0    # max time allowed to complete an entry/exit sequence
RELOCK_HOLD_S = 0.5         # beams must be clear + flap closed for this long before relock
BEAM_STUCK_S = 30.0         # a beam blocked continuously this long -> BEAM_STUCK fault
SERVO_MOVE_TIMEOUT_S = 2.0  # latch must reach the commanded position within this long
FLAP_CLOSE_WAIT_S = 0.5     # FIX (MS4): after a passage, wait up to this long for the flap to swing shut before engaging
SERVO_SETTLE_S = 1.0        # assume the servo has arrived after this long (no position feedback in this BOM)

# --- Servo calibration -----------------------------------------------------
# Pulse widths in seconds for a typical 9 g positional servo (SER0039 or
# similar). These are starting values — see the calibration step before you
# trust them on your actual hardware.
SERVO_MIN_PULSE_S = 0.0006   # ~0.6 ms  -> one physical end of travel
SERVO_MAX_PULSE_S = 0.0024   # ~2.4 ms  -> the other end of travel
LATCH_RELEASED_ANGLE = 0    # degrees, -90..90 range used by gpiozero AngularServo
LATCH_ENGAGED_ANGLE = 90

# --- Watchdog --------------------------------------------------------------
WATCHDOG_PING_S = 5.0  # how often main.py tells systemd "I'm still alive"
CLASSIFY_INTERVAL_S = 0.5
