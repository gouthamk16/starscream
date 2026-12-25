"""Flies the drone that scripts/fly.sh started: take off, hover, then a straight run at a given speed.

Prints what the simulator measured and exits with 1 if the drone missed a target.
"""
import argparse
import sys
import time
from dataclasses import dataclass
from math import acos, degrees, hypot

from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mavlink

ALTITUDE = 10.0
# MAVLink masks name the fields to ignore. Both hold the height and face north.
HOLD_POSITION = 0b100111111000
CRUISE = 0b100111100011


@dataclass(frozen=True)
class Sample:
    """Simulator truth: seconds, NED velocity in m/s, height and tilt."""

    time: float
    velocity: tuple[float, float, float]
    height: float
    tilt: float

    @property
    def speed(self) -> float:
        return hypot(self.velocity[0], self.velocity[1])


class Pilot:
    def __init__(self, address: str) -> None:
        self.link = mavutil.mavlink_connection(address)
        if self.link.wait_heartbeat(timeout=60) is None:
            sys.exit(f'No PX4 heartbeat on {address}. Is scripts/fly.sh running?')
        self.command(mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, mavlink.MAVLINK_MSG_ID_HIL_STATE_QUATERNION, 20000)
        self.ground = self.sample().height

    def command(self, command: int, *params: float) -> None:
        padded = [*params, *[0] * (7 - len(params))]
        self.link.mav.command_long_send(1, 1, command, 0, *padded)

    def setpoint(self, mask: int, position: tuple = (0, 0, 0), velocity: tuple = (0, 0, 0)) -> None:
        self.link.mav.set_position_target_local_ned_send(
            0, 1, 1, mavlink.MAV_FRAME_LOCAL_NED, mask, *position, *velocity, 0, 0, 0, 0, 0
        )

    def sample(self) -> Sample:
        msg = self.link.recv_match(type='HIL_STATE_QUATERNION', blocking=True, timeout=10)
        if msg is None:
            sys.exit('PX4 stopped sending the simulator state.')
        _, x, y, _ = msg.attitude_quaternion
        tilt = degrees(acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        return Sample(msg.time_usec / 1e6, (msg.vx / 100, msg.vy / 100, msg.vz / 100), msg.alt / 1000, tilt)

    def fly(self, seconds: float, mask: int, **target: tuple) -> list[Sample]:
        samples = [self.sample()]
        while samples[-1].time - samples[0].time < seconds:
            self.setpoint(mask, **target)
            samples.append(self.sample())
        return samples

    def take_off(self) -> None:
        hover = {'position': (0, 0, -ALTITUDE)}
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            self.fly(1, HOLD_POSITION, **hover)
            self.command(mavlink.MAV_CMD_DO_SET_MODE, 1, 6)  # PX4 offboard
            self.command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            if self.sample().height - self.ground > 0.5:
                return
        sys.exit('The drone did not take off within 60 s.')


def report(name: str, samples: list[Sample], ground: float) -> None:
    heights = [sample.height - ground for sample in samples]
    print(
        f'{name}: speed {min(s.speed for s in samples):.2f} to {max(s.speed for s in samples):.2f} m/s, '
        f'height {min(heights):.2f} to {max(heights):.2f} m, '
        f'tilt up to {max(s.tilt for s in samples):.1f} deg', flush=True,
    )


def check(pilot: Pilot, speed: float, seconds: float) -> bool:
    hold = (0, 0, -ALTITUDE)
    pilot.fly(6, HOLD_POSITION, position=hold)
    hover = pilot.fly(5, HOLD_POSITION, position=hold)
    report('Hover', hover, pilot.ground)
    run = pilot.fly(seconds, CRUISE, position=hold, velocity=(speed, 0, 0))
    report('Run', run, pilot.ground)
    fast = next((s for s in run if s.speed > 0.95 * speed), None)
    if fast:
        print(f'Reached 95% of {speed:g} m/s in {fast.time - run[0].time:.2f} s')
    stop = pilot.fly(8, CRUISE, position=hold)
    report('Stop', stop[-50:], pilot.ground)

    steady = max(s.speed for s in hover + stop[-50:]) < 0.5
    level = max(abs(s.height - pilot.ground - ALTITUDE) for s in run + stop) < 2
    return steady and level and fast is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed', type=float, default=20, help='m/s, flown north')
    parser.add_argument('--seconds', type=float, default=8, help='length of the run')
    parser.add_argument('--address', default='udpin:127.0.0.1:14540')
    args = parser.parse_args()

    pilot = Pilot(args.address)
    pilot.take_off()
    sys.exit(0 if check(pilot, args.speed, args.seconds) else 1)


if __name__ == '__main__':
    main()
