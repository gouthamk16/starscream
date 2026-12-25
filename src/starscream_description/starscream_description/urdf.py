"""URDF for RViz, PyBullet, Isaac Sim and anything else that reads it. It has no aerodynamics."""
from math import pi
from xml.etree.ElementTree import Element

import numpy as np

from starscream_description.geometry import Inertial, Link
from starscream_description.params import MOTOR
from starscream_description.vehicle import Shape, Vehicle, rotor_mesh
from starscream_description.xml import add, inertia_terms, mesh_name, numbers, rgba

MESHES = 'package://starscream_description/models/starscream/meshes'
# Importers give a link without inertia a mass of 1 kg, so the sensor frames get a speck.
SPECK = Inertial(1e-6, np.zeros(3), np.eye(3) * 1e-9)


def build_urdf(vehicle: Vehicle) -> Element:
    robot = Element('robot', name='starscream')
    base = _add_link(robot, vehicle.base, 'base')
    for shape in vehicle.shapes:
        _add_collision(base, shape)
    for index, rotor in enumerate(vehicle.rotors):
        _add_link(robot, rotor, rotor_mesh(index))
        joint = _add_joint(robot, rotor.name, 'continuous', rotor.origin)
        add(joint, 'axis', xyz='0 0 1')
        add(joint, 'limit', effort=f'{MOTOR.max_thrust * MOTOR.moment_ratio:.4g}', velocity=MOTOR.max_speed)
    _add_frame(robot, 'imu_link', np.zeros(3))
    _add_frame(robot, 'gps_link', vehicle.gps_position)
    _add_frame(robot, 'flow_link', vehicle.flow_position, pitch=pi / 2)
    for mount in vehicle.cameras:
        _add_frame(robot, f'{mount.camera.name}_link', mount.position, mount.pitch)
        # ROS image convention: z forward, x right, y down.
        optical = f'{mount.camera.name}_optical_frame'
        _add_inertial(add(robot, 'link', name=optical), SPECK)
        _add_joint(robot, optical, 'fixed', np.zeros(3), (-pi / 2, 0, -pi / 2), f'{mount.camera.name}_link')
    return robot


def _add_link(robot: Element, source: Link, prefix: str) -> Element:
    link = add(robot, 'link', name=source.name)
    _add_inertial(link, source.inertial)
    for color in source.meshes:
        name = mesh_name(prefix, color)
        visual = add(link, 'visual', name=name)
        add(add(visual, 'geometry'), 'mesh', filename=f'{MESHES}/{name}.stl')
        add(add(visual, 'material', name=color), 'color', rgba=rgba(color))
    return link


def _add_inertial(link: Element, inertial: Inertial) -> None:
    element = add(link, 'inertial')
    add(element, 'origin', xyz=numbers(inertial.com), rpy='0 0 0')
    add(element, 'mass', value=f'{inertial.mass:.6g}')
    add(element, 'inertia', **inertia_terms(inertial.inertia))


def _add_collision(link: Element, shape: Shape) -> None:
    collision = add(link, 'collision', name=shape.name)
    add(collision, 'origin', xyz=numbers(shape.position), rpy='0 0 0')
    geometry = add(collision, 'geometry')
    if shape.kind == 'box':
        add(geometry, 'box', size=numbers(shape.size))
    else:
        add(geometry, 'cylinder', radius=shape.size[0], length=f'{shape.size[1]:.6g}')


def _add_joint(
    robot: Element, child: str, kind: str, xyz: np.ndarray,
    rpy: tuple[float, float, float] = (0, 0, 0), parent: str = 'base_link',
) -> Element:
    joint = add(robot, 'joint', name=f'{child}_joint', type=kind)
    add(joint, 'origin', xyz=numbers(xyz), rpy=numbers(rpy))
    add(joint, 'parent', link=parent)
    add(joint, 'child', link=child)
    return joint


def _add_frame(robot: Element, name: str, xyz: np.ndarray, pitch: float = 0) -> None:
    _add_inertial(add(robot, 'link', name=name), SPECK)
    _add_joint(robot, name, 'fixed', xyz, (0, pitch, 0))
