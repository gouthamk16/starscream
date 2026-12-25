"""MuJoCo model. Each motor is a thrust in newtons with its reaction torque."""
from math import atan, cos, degrees, radians, sin, tan
from xml.etree.ElementTree import Element

from starscream_description.geometry import Inertial, Link
from starscream_description.params import MOTOR, SPIN
from starscream_description.vehicle import CameraMount, Shape, Vehicle, rotor_mesh
from starscream_description.xml import add, mesh_name, numbers, rgba


def build_mjcf(vehicle: Vehicle) -> Element:
    root = Element('mujoco', model='starscream')
    add(root, 'compiler', angle='radian', meshdir='../models/starscream/meshes', autolimits='true')
    # Air density turns on MuJoCo's own body drag.
    add(root, 'option', timestep='0.002', density='1.225', viscosity='1.8e-5', integrator='implicitfast')
    defaults = add(root, 'default')
    add(add(defaults, 'default', **{'class': 'visual'}), 'geom', type='mesh', contype=0, conaffinity=0, group=2)
    add(add(defaults, 'default', **{'class': 'collision'}), 'geom', group=3)
    assets = add(root, 'asset')
    base = _add_airframe(root, vehicle)
    _add_meshes(assets, base, vehicle.base, 'base')
    for index, rotor in enumerate(vehicle.rotors):
        body = add(base, 'body', name=rotor.name, pos=numbers(rotor.origin))
        _add_inertial(body, rotor.inertial)
        _add_meshes(assets, body, rotor, rotor_mesh(index))
        add(body, 'site', name=f'thrust_{index}')
    _add_motors(root)
    _add_sensors(root)
    hover = f'{vehicle.mass * 9.81 / 4:.5g}'
    add(add(root, 'keyframe'), 'key', name='hover', qpos='0 0 1 1 0 0 0', ctrl=' '.join([hover] * 4))
    return root


def _add_airframe(root: Element, vehicle: Vehicle) -> Element:
    base = add(add(root, 'worldbody'), 'body', name='base_link', pos=numbers([0, 0, vehicle.ground_clearance]))
    add(base, 'freejoint', name='root')
    _add_inertial(base, vehicle.base.inertial)
    add(base, 'site', name='imu')
    for shape in vehicle.shapes:
        _add_collision(base, shape)
    for mount in vehicle.cameras:
        if mount.camera.kind == 'camera':
            _add_camera(base, mount)
    return base


def _add_inertial(body: Element, inertial: Inertial) -> None:
    tensor = inertial.inertia
    full = [tensor[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    add(body, 'inertial', pos=numbers(inertial.com), mass=f'{inertial.mass:.6g}', fullinertia=numbers(full))


def _add_meshes(assets: Element, body: Element, link: Link, prefix: str) -> None:
    for color in link.meshes:
        name = mesh_name(prefix, color)
        if assets.find(f"mesh[@name='{name}']") is None:
            add(assets, 'mesh', name=name, file=f'{name}.stl')
        add(body, 'geom', mesh=name, rgba=rgba(color), **{'class': 'visual'})


def _add_collision(body: Element, shape: Shape) -> None:
    # MuJoCo takes half sizes.
    size = [value / 2 for value in shape.size] if shape.kind == 'box' else [shape.size[0], shape.size[1] / 2]
    add(
        body, 'geom', name=shape.name, type=shape.kind, size=numbers(size), pos=numbers(shape.position),
        **{'class': 'collision'},
    )


def _add_camera(body: Element, mount: CameraMount) -> None:
    camera = mount.camera
    vertical = 2 * atan(tan(radians(camera.hfov_deg) / 2) * camera.height / camera.width)
    up = (sin(mount.pitch), 0, cos(mount.pitch))
    add(
        body, 'camera', name=camera.name, pos=numbers(mount.position), xyaxes=f'0 -1 0 {numbers(up)}',
        fovy=f'{degrees(vertical):.5g}', resolution=f'{camera.width} {camera.height}',
    )


def _add_motors(root: Element) -> None:
    actuators = add(root, 'actuator')
    for index, spin in enumerate(SPIN):
        add(
            actuators, 'motor', name=f'motor_{index}', site=f'thrust_{index}',
            gear=numbers([0, 0, 1, 0, 0, -spin * MOTOR.moment_ratio]), ctrlrange=f'0 {MOTOR.max_thrust:.5g}',
        )


def _add_sensors(root: Element) -> None:
    sensors = add(root, 'sensor')
    add(sensors, 'gyro', name='gyro', site='imu')
    add(sensors, 'accelerometer', name='accelerometer', site='imu')
    add(sensors, 'framequat', name='orientation', objtype='site', objname='imu')
