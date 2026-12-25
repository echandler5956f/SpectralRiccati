import numpy as np

from style import phase_map

CONTOUR_BASE = 2.0
SHADE = .26


def paint(values):
    hue = phase_map()((np.angle(values) / (2 * np.pi)) % 1)[..., :3]
    level = np.log(np.abs(values)) / np.log(CONTOUR_BASE)
    return np.clip(hue * (1 - SHADE * (level - np.floor(level)))[..., None], 0, 1)
