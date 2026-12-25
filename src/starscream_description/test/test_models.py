from math import isclose
from pathlib import Path
from xml.etree.ElementTree import parse

import numpy as np
import pytest

from starscream_description.generate import PACKAGE, generate
from starscream_description.geometry import solid_inertial
from starscream_description.params import MOTOR, SPIN
from starscream_description.vehicle import load_vehicle

FILES = ('models/starscream/model.sdf', 'urdf/starscream.urdf', 'mjcf/starscream.xml')
BOX_FACES = (
    (0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4),
    (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5),
)


@pytest.fixture(scope='module')
def vehicle():
    return load_vehicle()


def test_box_inertia_matches_the_formula():
    size = np.array([0.1, 0.2, 0.3])
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)]) * size
    box = solid_inertial(corners[np.array(BOX_FACES)], 2.0)
    expected = 2.0 / 12 * np.array([0.2**2 + 0.3**2, 0.1**2 + 0.3**2, 0.1**2 + 0.2**2])
    assert np.allclose(box.com, size / 2)
    assert np.allclose(box.inertia, np.diag(expected))


def test_drone_balances_between_its_motors(vehicle):
    links = [(vehicle.base.origin, vehicle.base.inertial), *((r.origin, r.inertial) for r in vehicle.rotors)]
    com = sum(part.mass * (origin + part.com) for origin, part in links) / vehicle.mass
    assert np.allclose(com, 0, atol=5e-4)
    assert np.allclose(sum(rotor.origin[:2] for rotor in vehicle.rotors), 0, atol=1e-6)


def test_inertias_are_physical(vehicle):
    for link in (vehicle.base, *vehicle.rotors):
        a, b, c = np.linalg.eigvalsh(link.inertial.inertia)
        assert a > 0 and a + b >= c


def test_thrust_leaves_room_for_aggressive_flight(vehicle):
    assert 4 * MOTOR.max_thrust / (vehicle.mass * 9.81) > 6


def test_formats_agree_on_mass(vehicle):
    sdf, urdf, mjcf = (parse(PACKAGE / file) for file in FILES)
    masses = (
        sum(float(mass.text) for mass in sdf.iter('mass')),
        sum(float(mass.get('value')) for mass in urdf.iter('mass')),
        sum(float(body.get('mass')) for body in mjcf.iter('inertial')),
    )
    assert all(isclose(mass, vehicle.mass, abs_tol=0.003) for mass in masses)


def test_px4_airframe_matches_the_model(vehicle):
    lines = (PACKAGE / 'px4/22001_gz_starscream').read_text().splitlines()
    values = {words[2]: words[3] for words in map(str.split, lines) if words[:2] == ['param', 'set-default']}
    for i, rotor in enumerate(vehicle.rotors):
        # PX4 measures y to the right.
        assert isclose(float(values[f'CA_ROTOR{i}_PX']), rotor.origin[0], abs_tol=1e-4)
        assert isclose(float(values[f'CA_ROTOR{i}_PY']), -rotor.origin[1], abs_tol=1e-4)
        assert float(values[f'CA_ROTOR{i}_KM']) == SPIN[i] * MOTOR.moment_ratio


def test_committed_models_are_up_to_date(tmp_path):
    generate(tmp_path)
    meshes = [path.relative_to(tmp_path) for path in tmp_path.rglob('*.stl')]
    assert len(meshes) > 10
    for file in (*map(Path, FILES), *meshes):
        assert (tmp_path / file).read_bytes() == (PACKAGE / file).read_bytes(), f'{file}: run generate again'
