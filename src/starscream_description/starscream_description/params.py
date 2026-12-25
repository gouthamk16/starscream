"""Every number the simulator models share. Sources are in the design spec."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Motor:
    # Fitted to the Koko 2207 1950KV + Gemfan 51433-3 bench table on 6S.
    thrust_coef: float = 1.5e-6  # N/(rad/s)^2
    moment_ratio: float = 0.015  # N m of drag torque per N of thrust
    max_speed: float = 3191.0  # rad/s, full throttle on the bench
    # Identified on a 966 g racer with 5.1 inch propellers (MonoRace, arXiv 2601.15222).
    rotor_drag: float = 5.19e-5
    time_up: float = 0.0125  # s, as PX4's x500
    time_down: float = 0.025

    @property
    def max_thrust(self) -> float:
        return self.thrust_coef * self.max_speed**2


@dataclass(frozen=True)
class BodyDrag:
    """Quadratic drag in N/(m/s)^2 and linear climb damping in N/(m/s)."""

    # x and y come from the same MonoRace fit, z is an estimate from the top area.
    x: float = 3.96e-3
    y: float = 1.459e-2
    z: float = 1.45e-2
    climb: float = 0.11


@dataclass(frozen=True)
class Camera:
    name: str
    body: str  # the part in the 3D design that gives its pose
    width: int
    height: int
    hfov_deg: float
    rate: int
    kind: str = 'camera'  # or 'depth_camera'
    pixel: str = 'R8G8B8'
    near: float = 0.1
    far: float = 100.0


MOTOR = Motor()
DRAG = BodyDrag()
CAMERAS = (
    Camera('stereo_left', 'left_camera', 1280, 800, 80, 60, pixel='L8'),
    Camera('stereo_right', 'right_camera', 1280, 800, 80, 60, pixel='L8'),
    Camera('depth', 'left_camera', 640, 400, 80, 30, kind='depth_camera', pixel='R_FLOAT32', near=0.3, far=20),
    Camera('tracking', 'colour_camera', 1280, 720, 90, 60),
)

# PX4 motor order: front right, rear left, front left, rear right.
ROTORS = ('ccw_bells[0]', 'ccw_bells[1]', 'cw_bells[0]', 'cw_bells[1]')
SPIN = (1, 1, -1, -1)  # +1 is counter-clockwise from above

# Height of the base frame over the underside of the main plate: the design's balance point.
BASE_HEIGHT_MM = 26.2
