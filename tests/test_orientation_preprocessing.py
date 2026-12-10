"""Unit tests for NIfTI orientation canonicalization and affine-norm spacing."""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from monai import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "RADAR_inference"))

from preprocess_utils import (  # noqa: E402
    CANONICAL_AXCODES,
    extract_voxel_spacing,
    load_and_canonicalize_nifti,
)


def _make_synthetic_las_phantom():
    """Create an asymmetric synthetic CT phantom and organ mask in canonical LAS."""
    vol = np.full((32, 40, 24), -300.0, dtype=np.float32)
    mask = np.zeros((32, 40, 24), dtype=np.uint8)
    vol[4:12, 6:18, 2:10] = 220.0
    mask[4:12, 6:18, 2:10] = 1
    vol[14:26, 20:34, 12:20] = 90.0
    mask[14:26, 20:34, 12:20] = 2

    affine = np.diag([-0.8, 0.9, 2.5, 1.0])
    affine[:3, 3] = [100.0, -50.0, -20.0]
    return nib.Nifti1Image(vol, affine), nib.Nifti1Image(mask, affine)


def _reorient_nifti(img: nib.Nifti1Image, target_codes: tuple) -> nib.Nifti1Image:
    src_ornt = nib.io_orientation(img.affine)
    dst_ornt = nib.orientations.axcodes2ornt(target_codes)
    xform = nib.orientations.ornt_transform(src_ornt, dst_ornt)
    return img.as_reoriented(xform)


def _preprocess_to_model_tensor(nifti_path: Path) -> torch.Tensor:
    res, target_size, _ = load_and_canonicalize_nifti({"image": str(nifti_path)}, keys=["image"])
    trans = transforms.Compose(
        [
            transforms.Resized(spatial_size=target_size, keys=["image"], mode="trilinear"),
            transforms.Transposed(keys=["image"], indices=(0, 3, 2, 1)),
        ]
    )
    out = trans(res)["image"]
    return out.as_tensor() if hasattr(out, "as_tensor") else out


@pytest.mark.parametrize(
    "axcodes",
    [
        ("R", "A", "S"),
        ("L", "P", "S"),
        ("L", "P", "I"),
        ("R", "P", "I"),
        ("I", "P", "L"),  # permuted axes (e.g., KiTS23): zero diagonal entries in affine
        ("P", "I", "L"),  # all-zero diagonal entries in affine
    ],
)
def test_non_canonical_orientations_match_las_reference(tmp_path, axcodes):
    ref_img, _ = _make_synthetic_las_phantom()
    ref_path = tmp_path / "ref_las.nii.gz"
    nib.save(ref_img, ref_path)
    ref_tensor = _preprocess_to_model_tensor(ref_path)

    variant_img = _reorient_nifti(ref_img, axcodes)
    variant_path = tmp_path / f"variant_{''.join(axcodes)}.nii.gz"
    nib.save(variant_img, variant_path)

    res, target_size, spacing = load_and_canonicalize_nifti({"image": str(variant_path)})
    assert nib.aff2axcodes(np.asarray(res["image"].affine)) == tuple(CANONICAL_AXCODES)
    assert np.allclose(spacing, (0.8, 0.9, 2.5), atol=1e-5)
    assert all(dim >= 1 for dim in target_size)

    variant_tensor = _preprocess_to_model_tensor(variant_path)
    assert variant_tensor.shape == ref_tensor.shape
    assert torch.allclose(variant_tensor, ref_tensor, atol=1e-6)


def test_oblique_affine_uses_column_norms(tmp_path):
    vol = np.full((32, 40, 26), -300.0, dtype=np.float32)
    vol[4:12, 6:18, 2:10] = 220.0
    base_affine = np.diag([-0.8, 0.9, 2.5, 1.0])
    base_affine[:3, 3] = [100.0, -50.0, -20.0]

    theta = np.deg2rad(25.0)
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta), 0.0],
            [0.0, np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    oblique_affine = rot_x @ base_affine
    oblique_path = tmp_path / "oblique.nii.gz"
    nib.save(nib.Nifti1Image(vol, oblique_affine), oblique_path)

    res, target_size, spacing = load_and_canonicalize_nifti({"image": str(oblique_path)})
    assert np.allclose(spacing, (0.8, 0.9, 2.5), atol=1e-5)
    assert extract_voxel_spacing(res, key="image") == pytest.approx((0.8, 0.9, 2.5), abs=1e-5)
    # Column-norm spacing preserves true physical depth (26 * 2.5 / 5.0 = 13 vs 11 from diagonal)
    assert target_size[2] >= 12
    assert abs(oblique_affine[2, 2]) < 2.3  # confirms diagonal-only spacing would underestimate


def test_save_imaged_after_canonicalization(tmp_path):
    """Verify SaveImaged works cleanly after Orientationd + Resized (process_img path)."""
    ref_img, _ = _make_synthetic_las_phantom()
    ipl_img = _reorient_nifti(ref_img, ("I", "P", "L"))
    src_path = tmp_path / "case_ipl.nii.gz"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    nib.save(ipl_img, src_path)

    res, target_size, _ = load_and_canonicalize_nifti({"image": str(src_path)}, keys=["image"])
    trans = transforms.Compose(
        [
            transforms.Resized(spatial_size=target_size, keys=["image"], mode="trilinear"),
            transforms.SaveImaged(
                output_dir=out_dir,
                keys=["image"],
                output_postfix="",
                separate_folder=False,
                resample=False,
            ),
        ]
    )
    trans(res)

    saved = nib.load(out_dir / "case_ipl.nii.gz")
    assert saved.shape == tuple(target_size)
    assert nib.aff2axcodes(saved.affine) == tuple(CANONICAL_AXCODES)


def test_joint_image_and_label_orientation_alignment(tmp_path):
    ref_img, ref_mask = _make_synthetic_las_phantom()
    ref_img_p, ref_mask_p = tmp_path / "ref_img.nii.gz", tmp_path / "ref_mask.nii.gz"
    nib.save(ref_img, ref_img_p)
    nib.save(ref_mask, ref_mask_p)

    ipl_img = _reorient_nifti(ref_img, ("I", "P", "L"))
    ipl_mask = _reorient_nifti(ref_mask, ("I", "P", "L"))
    ipl_img_p, ipl_mask_p = tmp_path / "ipl_img.nii.gz", tmp_path / "ipl_mask.nii.gz"
    nib.save(ipl_img, ipl_img_p)
    nib.save(ipl_mask, ipl_mask_p)

    ref_res, ref_size, _ = load_and_canonicalize_nifti(
        {"image": str(ref_img_p), "label": str(ref_mask_p)}, keys=["image", "label"]
    )
    ipl_res, ipl_size, _ = load_and_canonicalize_nifti(
        {"image": str(ipl_img_p), "label": str(ipl_mask_p)}, keys=["image", "label"]
    )

    assert ipl_size == ref_size
    assert torch.equal(ipl_res["image"].as_tensor(), ref_res["image"].as_tensor())
    assert torch.equal(ipl_res["label"].as_tensor(), ref_res["label"].as_tensor())
