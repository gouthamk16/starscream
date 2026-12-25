"""Writes the Gazebo, URDF and MuJoCo models: python -m starscream_description.generate"""
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, indent

from starscream_description.geometry import write_stl
from starscream_description.mjcf import build_mjcf
from starscream_description.sdf import build_sdf
from starscream_description.urdf import build_urdf
from starscream_description.vehicle import Vehicle, load_vehicle, rotor_mesh
from starscream_description.xml import mesh_name

PACKAGE = Path(__file__).parent.parent


def write_xml(path: Path, root: Element) -> None:
    indent(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as file:
        ElementTree(root).write(file, encoding='UTF-8', xml_declaration=True)
        file.write(b'\n')


def write_meshes(folder: Path, vehicle: Vehicle) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    links = [('base', vehicle.base), *((rotor_mesh(i), vehicle.rotors[i]) for i in (0, 2))]
    for prefix, link in links:
        for color, triangles in link.meshes.items():
            write_stl(folder / f'{mesh_name(prefix, color)}.stl', triangles)


def generate(folder: Path) -> None:
    vehicle = load_vehicle()
    write_meshes(folder / 'models/starscream/meshes', vehicle)
    write_xml(folder / 'models/starscream/model.sdf', build_sdf(vehicle))
    write_xml(folder / 'urdf/starscream.urdf', build_urdf(vehicle))
    write_xml(folder / 'mjcf/starscream.xml', build_mjcf(vehicle))


if __name__ == '__main__':
    generate(PACKAGE)
