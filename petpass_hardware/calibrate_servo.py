import argparse
from gpiozero import AngularServo
import time

parser = argparse.ArgumentParser()
parser.add_argument("--min-pulse", type=float, default=0.0010)
parser.add_argument("--max-pulse", type=float, default=0.0020)
args = parser.parse_args()

servo = AngularServo(18, min_angle=-90, max_angle=90,
                      min_pulse_width=args.min_pulse, max_pulse_width=args.max_pulse)

print(f"Testing pulse range {args.min_pulse*1000:.2f}ms - {args.max_pulse*1000:.2f}ms")
for angle in [-90, 0, 90]:
    print(f"  -> angle {angle}")
    servo.angle = angle
    time.sleep(2)
