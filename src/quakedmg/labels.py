"""Label schemes and mapping between xBD (4 damage levels) and BRIGHT (3 classes).

Common scheme used across the project (same pixel values as BRIGHT):
    0 background, 1 intact, 2 damaged, 3 destroyed
"""

from __future__ import annotations

import numpy as np

BACKGROUND, INTACT, DAMAGED, DESTROYED = 0, 1, 2, 3
CLASS_NAMES = {BACKGROUND: "background", INTACT: "intact", DAMAGED: "damaged", DESTROYED: "destroyed"}

# xBD raster values: 0 background, 1 no-damage, 2 minor, 3 major, 4 destroyed, 5 un-classified
XBD_NO_DAMAGE, XBD_MINOR, XBD_MAJOR, XBD_DESTROYED, XBD_UNCLASSIFIED = 1, 2, 3, 4, 5
IGNORE_INDEX = 255


def xbd_to_common(mask: np.ndarray, minor_to: str = "damaged") -> np.ndarray:
    """Map an xBD damage mask to the common 3-class scheme.

    minor_to: "damaged" (default, mirrors BRIGHT's aggregation of intermediate levels)
              or "intact" (ablation, mirrors BRIGHT's conservative handling of ambiguous cases).
    Un-classified buildings become IGNORE_INDEX so they do not affect loss or metrics.
    """
    if minor_to not in ("damaged", "intact"):
        raise ValueError("minor_to must be 'damaged' or 'intact'")
    mask = np.asarray(mask)
    out = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
    out[mask == 0] = BACKGROUND
    out[mask == XBD_NO_DAMAGE] = INTACT
    out[mask == XBD_MINOR] = DAMAGED if minor_to == "damaged" else INTACT
    out[mask == XBD_MAJOR] = DAMAGED
    out[mask == XBD_DESTROYED] = DESTROYED
    out[mask == XBD_UNCLASSIFIED] = IGNORE_INDEX
    return out


def class_histogram(mask: np.ndarray) -> dict[str, int]:
    """Pixel count per common class (ignores IGNORE_INDEX)."""
    mask = np.asarray(mask)
    return {name: int((mask == code).sum()) for code, name in CLASS_NAMES.items()}
