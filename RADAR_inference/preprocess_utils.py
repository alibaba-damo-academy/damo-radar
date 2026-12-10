"""NIfTI orientation canonicalization and spacing utilities for RADAR preprocessing."""

from typing import Sequence, Tuple

import numpy as np
from monai import transforms

CANONICAL_AXCODES = "LAS"
DEFAULT_REF_SPACING = (1.0, 1.0, 5.0)


def extract_voxel_spacing(res: dict, key: str = "image") -> Tuple[float, float, float]:
    """Compute physical voxel spacing (mm) from the 3x3 affine column L2 norms.

    Reads the updated MetaTensor affine when present (required after
    ``Orientationd``), falling back to ``<key>_meta_dict["affine"]``. Using
    column norms instead of diagonal entries handles both permuted-axis
    orientations (e.g., IPL/PIL where diagonal entries are zero) and oblique
    (gantry-tilted) acquisitions.
    """
    image = res[key]
    affine = getattr(image, "affine", None)
    if affine is None:
        affine = res[f"{key}_meta_dict"]["affine"]
    affine_np = np.asarray(affine, dtype=np.float64)
    return tuple(float(np.linalg.norm(affine_np[:3, axis])) for axis in range(3))


def load_and_canonicalize_nifti(
    data: dict,
    keys: Sequence[str] = ("image",),
    axcodes: str = CANONICAL_AXCODES,
    ref_spacing: Tuple[float, float, float] = DEFAULT_REF_SPACING,
):
    """Load NIfTI volume(s), reorient to canonical axcodes, and compute resize shape.

    Returns ``(res, target_size, spacing)`` where ``res`` is the MONAI
    dictionary after ``LoadImaged`` and ``Orientationd(axcodes=axcodes)``,
    ``target_size`` is ``[H', W', D']`` resampled to ``ref_spacing`` (with each
    axis clamped to >= 1), and ``spacing`` is the post-reorientation voxel
    spacing in mm.
    """
    keys = list(keys)
    res = transforms.LoadImaged(keys=keys, image_only=False, ensure_channel_first=True)(data)
    res = transforms.Orientationd(keys=keys, axcodes=axcodes)(res)

    primary_key = keys[0]
    image = res[primary_key]
    spacing = extract_voxel_spacing(res, key=primary_key)
    _, h, w, d = image.shape
    scale = [spacing[i] / ref_spacing[i] for i in range(3)]
    target_size = [
        max(1, int(h * scale[0])),
        max(1, int(w * scale[1])),
        max(1, int(d * scale[2])),
    ]
    return res, target_size, spacing
