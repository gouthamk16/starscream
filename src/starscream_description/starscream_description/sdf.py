"""Gazebo model with the link, sensor and topic names that PX4's gz_bridge expects."""
from math import pi, radians
from xml.etree.ElementTree import Element

import numpy as np

from starscream_description.geometry import Inertial, Link
from starscream_description.params import DRAG, MOTOR, SPIN
from starscream_description.vehicle import ROTOR_RADIUS, CameraMount, Shape, Vehicle, rotor_mesh
from starscream_description.xml import add, inertia_terms, mesh_name, numbers, rgba

# Gazebo spins the visible rotor this much slower, so a 4 ms step can follow it.
SLOWDOWN = 20
SENSOR_MASS = 1e-3
IMU_NOISE = {'angular_velocity': (8.726646e-4,) * 3, 'linear_acceleration': (0.00637, 0.00637, 0.00686)}


def pose(position: np.ndarray, pitch: float = 0) -> str:
    return numbers([*position, 0, pitch, 0])


def build_sdf(vehicle: Vehicle) -> Element:
    root = Element('sdf', {'version': '1.9', 'xmlns:gz': 'http://gazebosim.org/schema'})
    model = add(root, 'model', name='starscream')
    add(model, 'pose', pose(np.array([0, 0, vehicle.ground_clearance])))
    add(model, 'self_collide', 'false')
    _add_base(model, vehicle)
    for index, rotor in enumerate(vehicle.rotors):
        _add_rotor(model, rotor, index)
    _add_range_finder(model, vehicle.flow_position)
    _add_flow_camera(model, vehicle.flow_position)
    for index in range(len(vehicle.rotors)):
        _add_motor(model, index)
    _add_body_drag(model)
    return root


def _add_base(model: Element, vehicle: Vehicle) -> None:
    link = add(model, 'link', name='base_link')
    _add_inertial(link, vehicle.base.inertial)
    _add_visuals(link, vehicle.base, 'base')
    for shape in vehicle.shapes:
        _add_collision(link, shape)
    _add_flight_sensors(link, vehicle.gps_position)
    for mount in vehicle.cameras:
        _add_camera(link, mount)


def _add_inertial(link: Element, inertial: Inertial) -> None:
    element = add(link, 'inertial')
    add(element, 'pose', pose(inertial.com))
    add(element, 'mass', f'{inertial.mass:.6g}')
    tensor = add(element, 'inertia')
    for tag, value in inertia_terms(inertial.inertia).items():
        add(tensor, tag, value)


def _add_visuals(link: Element, source: Link, prefix: str) -> None:
    for color in source.meshes:
        name = mesh_name(prefix, color)
        visual = add(link, 'visual', name=name)
        mesh = add(add(visual, 'geometry'), 'mesh')
        add(mesh, 'uri', f'model://starscream/meshes/{name}.stl')
        material = add(visual, 'material')
        add(material, 'ambient', rgba(color))
        add(material, 'diffuse', rgba(color))
        add(material, 'specular', '0.2 0.2 0.2 1')


def _add_collision(link: Element, shape: Shape) -> None:
    collision = add(link, 'collision', name=f'{shape.name}_collision')
    add(collision, 'pose', pose(shape.position))
    solid = add(add(collision, 'geometry'), shape.kind)
    if shape.kind == 'box':
        add(solid, 'size', numbers(shape.size))
    else:
        add(solid, 'radius', shape.size[0])
        add(solid, 'length', f'{shape.size[1]:.6g}')


def _add_sensor(link: Element, name: str, kind: str, rate: int) -> Element:
    sensor = add(link, 'sensor', name=name, type=kind)
    add(sensor, 'gz_frame_id', link.get('name'))
    add(sensor, 'always_on', 1)
    add(sensor, 'update_rate', rate)
    return sensor


def _add_noise(parent: Element, deviations: tuple[float, ...]) -> None:
    for axis, deviation in zip('xyz', deviations):
        noise = add(add(parent, axis), 'noise', type='gaussian')
        add(noise, 'mean', 0)
        add(noise, 'stddev', deviation)


def _add_flight_sensors(link: Element, gps_position: np.ndarray) -> None:
    """The same sensors and noise as PX4's x500_base."""
    imu = add(_add_sensor(link, 'imu_sensor', 'imu', 250), 'imu')
    for quantity, deviations in IMU_NOISE.items():
        _add_noise(add(imu, quantity), deviations)
    baro = add(_add_sensor(link, 'air_pressure_sensor', 'air_pressure', 50), 'air_pressure')
    noise = add(add(baro, 'pressure'), 'noise', type='gaussian')
    add(noise, 'mean', 0)
    add(noise, 'stddev', 3)
    magnetometer = _add_sensor(link, 'magnetometer_sensor', 'magnetometer', 100)
    add(magnetometer, 'pose', pose(gps_position))
    _add_noise(add(magnetometer, 'magnetometer'), (1e-4,) * 3)
    add(_add_sensor(link, 'navsat_sensor', 'navsat', 30), 'pose', pose(gps_position))


def _add_camera(link: Element, mount: CameraMount) -> None:
    camera = mount.camera
    sensor = _add_sensor(link, camera.name, camera.kind, camera.rate)
    add(sensor, 'pose', pose(mount.position, pitch=mount.pitch))
    add(sensor, 'topic', f'starscream/{camera.name}')
    _add_optics(sensor, radians(camera.hfov_deg), (camera.width, camera.height), camera.pixel, (camera.near, camera.far))


def _add_optics(
    sensor: Element, hfov: float, pixels: tuple[int, int], pixel: str, clip: tuple[float, float]
) -> None:
    optics = add(sensor, 'camera')
    add(optics, 'horizontal_fov', f'{hfov:.6g}')
    image = add(optics, 'image')
    add(image, 'width', pixels[0])
    add(image, 'height', pixels[1])
    add(image, 'format', pixel)
    limits = add(optics, 'clip')
    add(limits, 'near', clip[0])
    add(limits, 'far', clip[1])


def _add_rotor(model: Element, rotor: Link, index: int) -> None:
    link = add(model, 'link', name=rotor.name)
    add(link, 'pose', pose(rotor.origin))
    _add_inertial(link, rotor.inertial)
    _add_visuals(link, rotor, rotor_mesh(index))
    _add_collision(link, Shape(rotor.name, 'cylinder', (ROTOR_RADIUS, 0.008), np.array([0, 0, 0.004])))
    joint = add(model, 'joint', name=f'{rotor.name}_joint', type='revolute')
    add(joint, 'parent', 'base_link')
    add(joint, 'child', rotor.name)
    axis = add(joint, 'axis')
    add(axis, 'xyz', '0 0 1')
    limit = add(axis, 'limit')
    add(limit, 'lower', '-1e16')
    add(limit, 'upper', '1e16')


def _add_sensor_link(model: Element, name: str, position: np.ndarray, pitch: float = 0) -> Element:
    link = add(model, 'link', name=name)
    add(link, 'pose', pose(position, pitch=pitch))
    _add_inertial(link, Inertial(SENSOR_MASS, np.zeros(3), np.eye(3) * 1e-6))
    joint = add(model, 'joint', name=f'{name}_joint', type='fixed')
    add(joint, 'parent', 'base_link')
    add(joint, 'child', name)
    return link


def _add_range_finder(model: Element, position: np.ndarray) -> None:
    link = _add_sensor_link(model, 'lidar_sensor_link', position, pitch=pi / 2)
    lidar = add(_add_sensor(link, 'lidar', 'gpu_lidar', 50), 'lidar')
    scan = add(lidar, 'scan')
    for direction in ('horizontal', 'vertical'):
        line = add(scan, direction)
        for tag, value in (('samples', 1), ('resolution', 1), ('min_angle', 0), ('max_angle', 0)):
            add(line, tag, value)
    limits = add(lidar, 'range')
    for tag, value in (('min', 0.02), ('max', 50), ('resolution', 0.01)):
        add(limits, tag, value)


def _add_flow_camera(model: Element, position: np.ndarray) -> None:
    link = _add_sensor_link(model, 'flow_link', position)
    camera = _add_sensor(link, 'flow_camera', 'camera', 50)
    add(camera, 'pose', pose(np.zeros(3), pitch=pi / 2))
    _add_optics(camera, 0.733038, (100, 100), 'R8G8B8', (0.02, 50))
    _add_sensor(link, 'optical_flow', 'custom', 50).set('gz:type', 'optical_flow')


def _add_motor(model: Element, index: int) -> None:
    plugin = add(
        model, 'plugin', filename='gz-sim-multicopter-motor-model-system',
        name='gz::sim::systems::MulticopterMotorModel',
    )
    settings = {
        'jointName': f'rotor_{index}_joint',
        'linkName': f'rotor_{index}',
        'turningDirection': 'ccw' if SPIN[index] > 0 else 'cw',
        'timeConstantUp': MOTOR.time_up,
        'timeConstantDown': MOTOR.time_down,
        'maxRotVelocity': MOTOR.max_speed,
        'motorConstant': MOTOR.thrust_coef,
        'momentConstant': MOTOR.moment_ratio,
        'commandSubTopic': 'command/motor_speed',
        'motorNumber': index,
        'rotorDragCoefficient': MOTOR.rotor_drag,
        'rollingMomentCoefficient': 1e-6,
        'rotorVelocitySlowdownSim': SLOWDOWN,
        'motorType': 'velocity',
    }
    for tag, value in settings.items():
        add(plugin, tag, value)


def _add_body_drag(model: Element) -> None:
    plugin = add(
        model, 'plugin', filename='gz-sim-hydrodynamics-system', name='gz::sim::systems::Hydrodynamics'
    )
    settings = {
        'link_name': 'base_link',
        'xUabsU': -DRAG.x,
        'yVabsV': -DRAG.y,
        'zWabsW': -DRAG.z,
        'zW': -DRAG.climb,
        'disable_added_mass': 'true',
        'disable_coriolis': 'true',
    }
    for tag, value in settings.items():
        add(plugin, tag, value)
