import bz2
from pathlib import Path

import numpy as np

HEADER_SIZE_BYTES = 28
# OpenZL takes integers, so floating-point fields are read as raw bits
STAR_DTYPE = np.dtype(
    [
        ("right_ascension_bits", "<u8"),
        ("declination_bits", "<u8"),
        ("spectral_type", "<u2"),
        ("magnitude_centi", "<i2"),
        ("right_ascension_motion_bits", "<u4"),
        ("declination_motion_bits", "<u4"),
    ],
)


def read_star_catalog(path: Path) -> np.ndarray:
    data = bz2.decompress(path.read_bytes())
    return np.frombuffer(data, STAR_DTYPE, offset=HEADER_SIZE_BYTES)
