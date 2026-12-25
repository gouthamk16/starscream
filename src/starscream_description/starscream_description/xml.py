"""Small helpers that the three XML writers share."""
from xml.etree.ElementTree import Element, SubElement

import numpy as np


def add(parent: Element, tag: str, text: object = None, **attributes: object) -> Element:
    child = SubElement(parent, tag, {key: str(value) for key, value in attributes.items()})
    if text is not None:
        child.text = str(text)
    return child


def numbers(values: object) -> str:
    # Adding zero turns -0 into 0.
    return ' '.join(f'{value + 0.0:.6g}' for value in np.ravel(values))


def inertia_terms(tensor: np.ndarray) -> dict[str, str]:
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    return {f'i{"xyz"[i]}{"xyz"[j]}': f'{tensor[i, j]:.6g}' for i, j in pairs}


def rgba(color: str) -> str:
    return numbers([*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)), 1])


def mesh_name(prefix: str, color: str) -> str:
    return f'{prefix}_{color[1:]}'
