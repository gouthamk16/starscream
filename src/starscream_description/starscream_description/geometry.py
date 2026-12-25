"""Turns the geometry exported from 3D Builds into links with mass, inertia and meshes."""
import base64
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from starscream_description.params import BASE_HEIGHT_MM, ROTORS

# Screws and nuts count as mass, but their threads are too fine to be worth drawing.
STEEL = '#9a9ea6'


@dataclass(frozen=True)
class Body:
    name: str
    color: str
    mass: float  # kg
    rotation: np.ndarray  # part axes in the base frame
    position: np.ndarray  # part origin in the base frame, m
    triangles: np.ndarray  # n x 3 corners x 3, base frame, m


@dataclass(frozen=True)
class Inertial:
    mass: float
    com: np.ndarray
    inertia: np.ndarray  # about com


@dataclass(frozen=True)
class Link:
    name: str
    origin: np.ndarray  # in the base frame, m
    inertial: Inertial  # in the link frame
    meshes: dict[str, np.ndarray]  # color -> triangles in the link frame


def load_bodies(path: Path) -> list[Body]:
    with gzip.open(path, 'rt', encoding='utf8') as file:
        design = json.load(file)
    return [_body(raw, design['shapes'][raw['shape']]) for raw in design['bodies']]


def _body(raw: dict, shape: dict) -> Body:
    points = np.frombuffer(base64.b64decode(shape['positions']), '<f4').reshape(-1, 3)
    corners = np.frombuffer(base64.b64decode(shape['indices']), '<u4')
    # The export is column-major, in mm.
    pose = np.array(raw['matrix'], float).reshape(4, 4).T
    offset = pose[:3, 3] - [0, 0, BASE_HEIGHT_MM]
    placed = (points @ pose[:3, :3].T + offset) / 1000
    return Body(
        name=raw['id'].split('#')[1],
        color=raw['color'],
        mass=raw['grams'] / 1000,
        rotation=pose[:3, :3],
        position=offset / 1000,
        triangles=placed[corners].reshape(-1, 3, 3),
    )


def solid_inertial(triangles: np.ndarray, mass: float) -> Inertial:
    """Mass properties of a closed mesh, scaled to the part's stated mass."""
    a, b, c = triangles.transpose(1, 0, 2)
    volumes = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6
    total = volumes.sum()
    com = volumes @ (a + b + c) / 4 / total
    second = sum(np.einsum('i,ij,ik->jk', volumes / 20, p, p) for p in (a, b, c, a + b + c))
    spread = (second - total * np.outer(com, com)) * mass / total
    return Inertial(mass, com, np.trace(spread) * np.eye(3) - spread)


def combine(parts: list[Inertial]) -> Inertial:
    mass = sum(part.mass for part in parts)
    com = sum(part.mass * part.com for part in parts) / mass
    inertia = np.zeros((3, 3))
    for part in parts:
        arm = part.com - com
        inertia += part.inertia + part.mass * (arm @ arm * np.eye(3) - np.outer(arm, arm))
    return Inertial(mass, com, inertia)


def make_link(name: str, bodies: list[Body], origin: np.ndarray) -> Link:
    colors = sorted({body.color for body in bodies} - {STEEL})
    return Link(
        name=name,
        origin=origin,
        inertial=combine([solid_inertial(body.triangles - origin, body.mass) for body in bodies]),
        meshes={
            color: np.concatenate([body.triangles for body in bodies if body.color == color]) - origin
            for color in colors
        },
    )


def make_links(bodies: list[Body]) -> tuple[Link, list[Link]]:
    """The airframe, and the four rotors in PX4 motor order."""
    by_name = {body.name: body for body in bodies}
    spinning = [
        [by_name[bell.replace('bells', part)] for part in ('bells', 'props', 'nuts')]
        for bell in ROTORS
    ]
    moving = {body.name for rotor in spinning for body in rotor}
    base = make_link('base_link', [body for body in bodies if body.name not in moving], np.zeros(3))
    rotors = [
        make_link(f'rotor_{i}', rotor, rotor[1].position)
        for i, rotor in enumerate(spinning)
    ]
    return base, rotors


def write_stl(path: Path, triangles: np.ndarray) -> None:
    record = np.zeros(len(triangles), dtype=[('normal', '<3f4'), ('corners', '<9f4'), ('spare', '<u2')])
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    record['normal'] = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    record['corners'] = triangles.reshape(-1, 9)
    path.write_bytes(bytes(80) + len(triangles).to_bytes(4, 'little') + record.tobytes())
