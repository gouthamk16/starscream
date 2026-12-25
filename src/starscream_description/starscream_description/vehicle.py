"""The drone as every simulator format needs it: links, sensor poses and collision shapes."""
from dataclasses import dataclass
from math import asin
from pathlib import Path

import numpy as np

from starscream_description.geometry import Body, Link, load_bodies, make_links
from starscream_description.params import CAMERAS, SPIN, Camera

DESIGN = Path(__file__).parent.parent / 'design' / 'drone.built.json.gz'
FEET = ('feet[0]', 'feet[1]', 'feet[2]', 'feet[3]')
FOOT_RADIUS = 0.0048
ROTOR_RADIUS = 0.065


@dataclass(frozen=True)
class CameraMount:
    camera: Camera
    position: np.ndarray
    pitch: float  # rad, negative looks up


@dataclass(frozen=True)
class Shape:
    """A collision primitive. A box has three sizes, a cylinder a radius and a length."""

    name: str
    kind: str
    size: tuple[float, ...]
    position: np.ndarray


@dataclass(frozen=True)
class Vehicle:
    base: Link
    rotors: list[Link]
    cameras: list[CameraMount]
    flow_position: np.ndarray
    gps_position: np.ndarray
    shapes: list[Shape]

    @property
    def mass(self) -> float:
        return self.base.inertial.mass + sum(rotor.inertial.mass for rotor in self.rotors)

    @property
    def ground_clearance(self) -> float:
        return -min(float(mesh[..., 2].min()) for mesh in self.base.meshes.values())


def rotor_mesh(index: int) -> str:
    return 'rotor_ccw' if SPIN[index] > 0 else 'rotor_cw'


def load_vehicle(path: Path = DESIGN) -> Vehicle:
    bodies = load_bodies(path)
    by_name = {body.name: body for body in bodies}
    base, rotors = make_links(bodies)
    return Vehicle(
        base=base,
        rotors=rotors,
        cameras=[_mount(camera, by_name[camera.body]) for camera in CAMERAS],
        flow_position=_lowest_point(by_name['flow_sensor']),
        gps_position=by_name['gps'].position,
        shapes=_collision_shapes(by_name),
    )


def _mount(camera: Camera, body: Body) -> CameraMount:
    # The lens looks along the part's z and ends 11.5 mm in front of its board.
    axis = body.rotation[:, 2]
    return CameraMount(camera, body.position + axis * 0.0115, -asin(axis[2]))


def _lowest_point(body: Body) -> np.ndarray:
    low, high = _box(body)
    return np.array([*(low + high)[:2] / 2, low[2]])


def _box(*bodies: Body) -> tuple[np.ndarray, np.ndarray]:
    points = np.concatenate([body.triangles.reshape(-1, 3) for body in bodies])
    return points.min(0), points.max(0)


def _collision_shapes(by_name: dict[str, Body]) -> list[Shape]:
    boxes = {
        'fuselage': _box(by_name['deck'], by_name['left_panel'], by_name['right_panel']),
        'nose': _box(by_name['nose']),
        'battery': _box(by_name['battery']),
        'tail': _box(by_name['mast'], by_name['gps']),
    }
    shapes = [
        Shape(name, 'box', tuple(high - low), (low + high) / 2) for name, (low, high) in boxes.items()
    ]
    for i, foot in enumerate(FEET):
        low, high = _box(by_name[foot])
        shapes.append(Shape(f'foot_{i}', 'cylinder', (FOOT_RADIUS, high[2] - low[2]), (low + high) / 2))
    return shapes
