# PetPass — door-control package (Thy's part)

Covers the hardware side of PetPass (MS2 architecture): the two break-beam
sensors, the flap-closed switch, the servo latch, the door state machine,
and a stand-in for the recognition model your teammate is building. See the
accompanying write-up for the full walkthrough (Pi setup, wiring, and why
each file exists); this README is a quick reference once that's read.

## Files

| File | What it does | Needs hardware? |
|---|---|---|
| `config.py` | Every pin number and timing constant, in one place. | no |
| `gpio_io.py` | Reads the beams/switch, drives the servo, raises fault codes. | yes (or `simulate=True`) |
| `door_state_machine.py` | LOCKED/UNLOCKED/PASSAGE/WAIT_CLOSE/FAULT logic + direction detection. | no |
| `decision_stub.py` | Safe placeholder for the missing ML model. | no |
| `camera_service.py` | Motion trigger from the two USB cameras (optional). | yes (cameras) |
| `main.py` | Wires everything together; the thing you actually run. | depends on flags |
| `petpass-door.service` | systemd unit: auto-restart + watchdog. | — |
| `test_door_state_machine.py` | Unit tests, no hardware, no gpiozero. | no |

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Prove the logic works with no wiring at all:
python3 test_door_state_machine.py -v

# Run the real thing, no hardware, to see the event loop itself:
python3 main.py --simulate --auto-test-unlock 5

# On the actual Pi, wired up:
python3 main.py

# With the cameras' motion trigger too:
python3 main.py --with-camera
```

## Install as a service (after it works when run by hand)

```bash
sudo cp petpass-door.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now petpass-door
sudo systemctl status petpass-door
journalctl -u petpass-door -f
```

## Where your ML teammate's model plugs in

`decision_stub.py`'s `classify_frame()` method is the entire interface. It
takes a frame and returns `(pet_id, confidence)`. Today it always returns
`(None, 0.0)` unless a test unlock is armed. Swap in the real model there
and nothing else in this package has to change.
