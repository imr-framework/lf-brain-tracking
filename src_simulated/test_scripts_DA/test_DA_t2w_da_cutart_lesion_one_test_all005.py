#!/usr/bin/env python3
"""
Interactive one-test lesion/perturbation study on all 0.05T NHP LF volumes.

What this script does:
1) Iterates through subject folders under low-field base directory.
2) Opens one slice per volume and lets you click lesion locations.
3) Applies exactly one selected test (Nipah-like lesion or small perturbation).
4) Runs synthesis with the context-conditioned GAN for:
   - without change (clean LF)
   - with change (lesion/perturbation LF)
5) Saves paper-ready with/without comparison PNG + NIfTI outputs.

Example:
  /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
  src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
  --subjects all \
    --test-name nipah_like_lesion \
    --lesion-size medium

Quick runnable options:

1) All subjects, Nipah-like lesion (default paper use):
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name nipah_like_lesion --lesion-size medium

2) All subjects, small perturbation (noise+bias style):
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name small_perturbation --lesion-size small

3) Single subject focused run:
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects 59081 --test-name small_hyper_lesion --lesion-size large

4) Multiple selected subjects:
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects 26184,59081,59228 --test-name delete_region --lesion-size medium

5) Quick smoke test (first volume per subject):
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name noise_patch --lesion-size small --max-files-per-subject 1

6) Save outputs in a dedicated folder:
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name cut_art --lesion-size large \
    --output-dir niv_results/evaluate_lesion_test_final

7) Run without synthesis (only LF changed inputs + click maps):
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name local_bias --lesion-size medium --run-synthesis false

8) Use wider slice spread around click points:
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name nipah_like_lesion --lesion-size medium --point-slice-offsets -2,-1,0,1,2

9) Force re-run even if outputs already exist:
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name small_hypo_lesion --lesion-size small --skip-existing false

10) Sweep lesion size for the same test (paper ablation):
    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name nipah_like_lesion --lesion-size small

    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name nipah_like_lesion --lesion-size medium

    /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_one_test_all005.py \
    --subjects all --test-name nipah_like_lesion --lesion-size large

Available --test-name values:
    nipah_like_lesion, small_perturbation, noise_patch, local_bias,
    cut_art, delete_region, small_hyper_lesion, small_hypo_lesion

Available --lesion-size values:
    small, medium, large
"""

import argparse
import csv
import os
import re
import sys
from typing import Dict, List

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from tensorflow.keras.models import load_model


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src_simulated.cyclegan_models.models import InstanceNormalization
from src_simulated.test_scripts_DA.interactive_click_lesion_interface import (
    add_gaussian_blob,
    apply_cut_art,
    apply_local_bias_bumps,
    apply_noise_patches,
    build_context_vector,
    collect_click_points,
    delete_regions,
    expand_points_across_slices,
    insert_multi_lesions,
    normalize_for_display,
    parse_bool,
    parse_int_list,
    safe_int,
    synthesize_volume_context_model,
)


DEFAULT_BASE_DIR = "niv_raw_data/Nipah_IRF_data/Low_field_data_DA"
DEFAULT_OUTPUT_DIR = "niv_results/evaluate_lesion_test_final"
DEFAULT_MODEL = "niv_results/outputs_src_cyclegan_context/cyclegan_lfmri20t1w_lfsimulated_context_500_v1/g_AtoB_000500.keras"
DEFAULT_PARAMS_BASE = "niv_raw_data/Nipah_IRF_data/LFMRI_DATA_IRF_ALL_PARAMS_1"

TEST_CHOICES = [
    "nipah_like_lesion",
    "small_perturbation",
    "noise_patch",
    "local_bias",
    "cut_art",
    "delete_region",
    "small_hyper_lesion",
    "small_hypo_lesion",
]

LESION_SIZE_CONFIG = {
    "small": {
        "lesion_sigma": (2.0, 2.0, 1.4),
        "lesion_amp_hyper": 0.10,
        "lesion_amp_hypo": 0.08,
        "noise_patch_size": (10, 10, 3),
        "noise_sigma_ratio": 0.05,
        "bias_sigma": (8.0, 8.0, 2.2),
        "bias_strength": 0.12,
        "cut_hole_hw": (10, 10),
        "cut_z_half_width": 0,
        "delete_radius": (3, 3, 1),
        "delete_shell": 2,
    },
    "medium": {
        "lesion_sigma": (2.5, 2.5, 1.8),
        "lesion_amp_hyper": 0.14,
        "lesion_amp_hypo": 0.12,
        "noise_patch_size": (12, 12, 5),
        "noise_sigma_ratio": 0.08,
        "bias_sigma": (10.0, 10.0, 3.0),
        "bias_strength": 0.18,
        "cut_hole_hw": (14, 14),
        "cut_z_half_width": 1,
        "delete_radius": (4, 4, 2),
        "delete_shell": 2,
    },
    "large": {
        "lesion_sigma": (3.2, 3.2, 2.4),
        "lesion_amp_hyper": 0.18,
        "lesion_amp_hypo": 0.16,
        "noise_patch_size": (16, 16, 7),
        "noise_sigma_ratio": 0.11,
        "bias_sigma": (12.0, 12.0, 3.8),
        "bias_strength": 0.24,
        "cut_hole_hw": (20, 20),
        "cut_z_half_width": 2,
        "delete_radius": (6, 6, 3),
        "delete_shell": 3,
    },
}


def _list_subjects(base_dir: str) -> List[str]:
    if not os.path.isdir(base_dir):
        return []
    subjects = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    subjects.sort()
    return subjects


def _list_nifti(subject_dir: str) -> List[str]:
    files = [
        os.path.join(subject_dir, f)
        for f in os.listdir(subject_dir)
        if f.endswith(".nii") or f.endswith(".nii.gz")
    ]
    files.sort()
    return files


def _parse_subject_ids(subjects_arg: str, base_dir: str) -> List[str]:
    all_subjects = _list_subjects(base_dir)
    if len(all_subjects) == 0:
        return []

    raw = subjects_arg.strip().lower()
    if raw in {"all", "*"}:
        return all_subjects

    requested = [p.strip() for p in re.split(r"[,\s]+", subjects_arg) if p.strip()]
    missing = [s for s in requested if s not in all_subjects]
    if missing:
        raise ValueError(f"Requested subjects not found: {missing}")
    return requested


def _stem_from_path(path: str) -> str:
    name = os.path.basename(path)
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return os.path.splitext(name)[0]


def _delete_regions_with_size(volume: np.ndarray, points, radius=(4, 4, 2), shell_width=2) -> np.ndarray:
    """Delete multiple local regions and fill from neighborhood shell median."""
    out = volume.copy().astype(np.float32)
    h, w, d = out.shape
    rx, ry, rz = radius

    xx, yy, zz = np.meshgrid(np.arange(h), np.arange(w), np.arange(d), indexing="ij")
    for (cx, cy, cz) in points:
        lesion = (
            ((xx - cx) / max(rx, 1)) ** 2
            + ((yy - cy) / max(ry, 1)) ** 2
            + ((zz - cz) / max(rz, 1)) ** 2
        ) <= 1.0

        shell = (
            ((xx - cx) / max(rx + shell_width, 1)) ** 2
            + ((yy - cy) / max(ry + shell_width, 1)) ** 2
            + ((zz - cz) / max(rz + shell_width, 1)) ** 2
        ) <= 1.0
        shell = np.logical_and(shell, np.logical_not(lesion))

        fill = float(np.median(out[shell])) if np.any(shell) else float(np.median(out))
        out[lesion] = fill

    return out


def _apply_one_test(volume: np.ndarray, points, test_name: str, lesion_size: str = "medium") -> np.ndarray:
    out = volume.copy().astype(np.float32)
    if lesion_size not in LESION_SIZE_CONFIG:
        raise ValueError(f"Unsupported lesion size: {lesion_size}")
    cfg = LESION_SIZE_CONFIG[lesion_size]

    if test_name == "nipah_like_lesion":
        # Multi-focus mix of hyper/hypo lesions, intended as a Nipah-like stress pattern.
        mixed = out
        for i, p in enumerate(points):
            mode = "hyper" if i % 2 == 0 else "hypo"
            amp = cfg["lesion_amp_hyper"] if mode == "hyper" else cfg["lesion_amp_hypo"]
            mixed = add_gaussian_blob(mixed, p, sigma=cfg["lesion_sigma"], amplitude=amp, mode=mode)
        return mixed

    if test_name == "small_perturbation":
        out = apply_noise_patches(
            out,
            points,
            patch_size=cfg["noise_patch_size"],
            sigma_ratio=max(0.03, cfg["noise_sigma_ratio"] * 0.7),
        )
        out = apply_local_bias_bumps(
            out,
            points,
            sigma=cfg["bias_sigma"],
            strength=max(0.08, cfg["bias_strength"] * 0.7),
        )
        return out

    if test_name == "noise_patch":
        return apply_noise_patches(
            out,
            points,
            patch_size=cfg["noise_patch_size"],
            sigma_ratio=cfg["noise_sigma_ratio"],
        )

    if test_name == "local_bias":
        return apply_local_bias_bumps(
            out,
            points,
            sigma=cfg["bias_sigma"],
            strength=cfg["bias_strength"],
        )

    if test_name == "cut_art":
        return apply_cut_art(
            out,
            points,
            hole_hw=cfg["cut_hole_hw"],
            z_half_width=cfg["cut_z_half_width"],
        )

    if test_name == "delete_region":
        return _delete_regions_with_size(
            out,
            points,
            radius=cfg["delete_radius"],
            shell_width=cfg["delete_shell"],
        )

    if test_name == "small_hyper_lesion":
        lesion = out
        for p in points:
            lesion = add_gaussian_blob(
                lesion,
                p,
                sigma=cfg["lesion_sigma"],
                amplitude=cfg["lesion_amp_hyper"],
                mode="hyper",
            )
        return lesion

    if test_name == "small_hypo_lesion":
        lesion = out
        for p in points:
            lesion = add_gaussian_blob(
                lesion,
                p,
                sigma=cfg["lesion_sigma"],
                amplitude=cfg["lesion_amp_hypo"],
                mode="hypo",
            )
        return lesion

    raise ValueError(f"Unsupported test-name: {test_name}")


def _save_nifti(vol: np.ndarray, affine: np.ndarray, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    nib.save(nib.Nifti1Image(vol.astype(np.float32), affine), out_path)


def _save_points_preview(
    volume: np.ndarray,
    points,
    z_show: int,
    out_png: str,
    title: str,
    display_low_percentile: float = 1.0,
    display_high_percentile: float = 99.0,
    display_gamma: float = 1.0,
):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    z = safe_int(z_show, 0, volume.shape[2] - 1)
    img_slice = volume[:, :, z]
    p_low, p_high = np.percentile(img_slice, [display_low_percentile, display_high_percentile])
    if p_high - p_low > 1e-8:
        img = np.clip((img_slice - p_low) / (p_high - p_low), 0.0, 1.0)
    else:
        img = np.zeros_like(img_slice, dtype=np.float32)
    img = np.power(img, max(0.10, float(display_gamma)))
    img = np.rint(img * 255.0).astype(np.float32)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=220)
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=255.0)
    for i, (r, c, zz) in enumerate(points, start=1):
        if zz == z:
            ax.plot(c, r, marker="x", color="cyan", markersize=7, markeredgewidth=1.8)
            ax.text(c + 2, r + 2, str(i), color="yellow", fontsize=8, weight="bold")
    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout(pad=0.5)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _save_with_without_multislice(
    low_clean: np.ndarray,
    synth_clean: np.ndarray,
    low_changed: np.ndarray,
    synth_changed: np.ndarray,
    out_png: str,
    ncols: int = 7,
    display_low_percentile: float = 1.0,
    display_high_percentile: float = 99.0,
    display_gamma: float = 1.0,
):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    d = min(low_clean.shape[2], synth_clean.shape[2], low_changed.shape[2], synth_changed.shape[2])
    mid = d // 2
    half = max(ncols // 2, 1)
    start = max(mid - half, 0)
    end = min(start + ncols, d)
    slice_ids = list(range(start, end))

    def _norm(v):
        p_low, p_high = np.percentile(v, [display_low_percentile, display_high_percentile])
        if p_high - p_low < 1e-8:
            return np.zeros_like(v, dtype=np.float32)
        vv = np.power(np.clip((v - p_low) / (p_high - p_low), 0.0, 1.0), max(0.10, float(display_gamma)))
        return np.rint(vv * 255.0).astype(np.float32)

    a = _norm(low_clean)
    b = _norm(synth_clean)
    c = _norm(low_changed)
    dimg = _norm(synth_changed)
    diff = np.abs(dimg - b)
    mx = float(np.max(diff))
    if mx > 1e-8:
        diff = np.rint((diff / mx) * 255.0).astype(np.float32)
    else:
        diff = np.zeros_like(diff, dtype=np.float32)

    rows = [a, b, c, dimg, diff]
    row_titles = [
        "Without (LF input)",
        "Without -> Synthesized",
        "With change (LF input)",
        "With change -> Synthesized",
        "|Synth(with)-Synth(without)|",
    ]

    fig, axes = plt.subplots(5, len(slice_ids), figsize=(2.8 * len(slice_ids), 12.6), dpi=240)
    if len(slice_ids) == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]], [axes[3]], [axes[4]]])

    for r in range(5):
        for cidx, sidx in enumerate(slice_ids):
            ax = axes[r, cidx]
            if r == 4:
                ax.imshow(rows[r][:, :, sidx], cmap="hot", vmin=0.0, vmax=255.0)
            else:
                ax.imshow(rows[r][:, :, sidx], cmap="gray", vmin=0.0, vmax=255.0)
            ax.axis("off")
            if r == 0:
                ax.set_title(f"z={sidx}", fontsize=9)
        axes[r, 0].set_ylabel(row_titles[r], fontsize=11)

    plt.tight_layout(pad=0.5)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _relative_subject(base_dir: str, subject: str) -> str:
    return os.path.relpath(os.path.join(base_dir, subject), start=base_dir)


def main():
    parser = argparse.ArgumentParser(description="One interactive lesion/perturbation test on all 0.05T NHP data")
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR, help="Base folder containing subject folders")
    parser.add_argument("--subjects", default="all", help="Subject ids as CSV/space list, or 'all'")
    parser.add_argument("--test-name", default="nipah_like_lesion", choices=TEST_CHOICES, help="Single test to apply")
    parser.add_argument(
        "--lesion-size",
        default="medium",
        choices=["small", "medium", "large"],
        help="Size profile for lesion/perturbation extent",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output root")
    parser.add_argument("--model-path", default=DEFAULT_MODEL, help="Generator model path")
    parser.add_argument("--context-params-base", default=DEFAULT_PARAMS_BASE, help="JSON parameter directory")
    parser.add_argument("--field-strength", type=float, default=0.05, help="Context field strength")
    parser.add_argument("--scale-context", type=parse_bool, default=True, help="Scale context channels")
    parser.add_argument("--run-synthesis", type=parse_bool, default=True, help="Run synthesis for with/without")
    parser.add_argument("--max-clicks", type=int, default=4, help="Max click points per volume")
    parser.add_argument("--slice-index", type=int, default=-1, help="Click slice index; -1 uses middle")
    parser.add_argument(
        "--point-slice-offsets",
        type=str,
        default="-1,0,1",
        help="Apply each click across neighboring slices, e.g. -2,-1,0,1,2",
    )
    parser.add_argument("--ncols", type=int, default=7, help="Slices shown in paper-style with/without PNG")
    parser.add_argument("--display-low-percentile", type=float, default=1.0, help="Low percentile for display contrast")
    parser.add_argument("--display-high-percentile", type=float, default=99.0, help="High percentile for display contrast")
    parser.add_argument("--display-gamma", type=float, default=1.0, help="Gamma correction; values above 1.0 darken, below 1.0 brighten")
    parser.add_argument("--max-files-per-subject", type=int, default=0, help="0 means all files")
    parser.add_argument("--skip-existing", type=parse_bool, default=True, help="Skip cases with existing final PNG")
    args = parser.parse_args()

    if not os.path.isdir(args.base_dir):
        raise FileNotFoundError(f"Base dir not found: {args.base_dir}")

    subjects = _parse_subject_ids(args.subjects, args.base_dir)
    if len(subjects) == 0:
        raise ValueError("No subjects resolved from --subjects")

    g_model = None
    if args.run_synthesis:
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Model not found: {args.model_path}")
        print(f"[INFO] Loading model: {args.model_path}")
        g_model = load_model(
            args.model_path,
            compile=False,
            custom_objects={"InstanceNormalization": InstanceNormalization},
        )

    os.makedirs(args.output_dir, exist_ok=True)
    offsets = parse_int_list(args.point_slice_offsets)
    if len(offsets) == 0:
        offsets = [0]

    print(f"[INFO] base-dir: {args.base_dir}")
    print(f"[INFO] subjects: {subjects}")
    print(f"[INFO] test-name: {args.test_name}")
    print(f"[INFO] lesion-size: {args.lesion_size}")
    print(f"[INFO] output-dir: {args.output_dir}")
    print(f"[INFO] run-synthesis: {args.run_synthesis}")
    print(f"[INFO] point-slice-offsets: {offsets}")

    summary_rows: List[Dict[str, object]] = []
    total_cases = 0

    for subject_id in subjects:
        subject_dir = os.path.join(args.base_dir, subject_id)
        if not os.path.isdir(subject_dir):
            print(f"[SKIP] Missing subject folder: {subject_dir}")
            continue

        files = _list_nifti(subject_dir)
        if args.max_files_per_subject > 0:
            files = files[: args.max_files_per_subject]
        if len(files) == 0:
            print(f"[SKIP] No NIfTI files: {subject_dir}")
            continue

        print(f"\n===== Subject {subject_id}: {len(files)} volume(s) =====")

        for idx, nii_path in enumerate(files, start=1):
            stem = _stem_from_path(nii_path)
            case_root = os.path.join(args.output_dir, subject_id, stem, args.test_name)
            out_nii = os.path.join(case_root, "nii")
            out_png = os.path.join(case_root, "png")
            os.makedirs(out_nii, exist_ok=True)
            os.makedirs(out_png, exist_ok=True)

            final_png = os.path.join(out_png, f"{stem}_{args.test_name}_with_without.png")
            if args.skip_existing and os.path.exists(final_png):
                print(f"[SKIP] Existing output: {final_png}")
                continue

            print(f"\n[{subject_id} {idx}/{len(files)}] {os.path.basename(nii_path)}")
            nii = nib.load(nii_path)
            vol = nii.get_fdata().astype(np.float32)
            if vol.ndim != 3:
                print(f"[SKIP] Expected 3D volume, got {vol.shape}")
                continue

            z_click = vol.shape[2] // 2 if args.slice_index < 0 else safe_int(args.slice_index, 0, vol.shape[2] - 1)
            print(f"[INFO] Click on slice z={z_click}. Press Enter when done.")
            clicked_points = collect_click_points(
                vol,
                slice_idx=z_click,
                max_clicks=max(1, min(args.max_clicks, 8)),
                display_low_percentile=args.display_low_percentile,
                display_high_percentile=args.display_high_percentile,
                display_gamma=args.display_gamma,
            )
            if len(clicked_points) == 0:
                print("[SKIP] No points selected for this volume")
                continue

            points = expand_points_across_slices(clicked_points, vol.shape[2], offsets)
            changed = _apply_one_test(vol, points, args.test_name, lesion_size=args.lesion_size)

            context_vec = build_context_vector(
                input_nii=nii_path,
                params_base_path=args.context_params_base,
                field_strength=float(args.field_strength),
                scale_context=bool(args.scale_context),
            )

            synth_clean = None
            synth_changed = None
            if g_model is not None:
                synth_clean = synthesize_volume_context_model(g_model, vol, context_vec=context_vec, batch_size=1)
                synth_changed = synthesize_volume_context_model(g_model, changed, context_vec=context_vec, batch_size=1)

            _save_nifti(vol, nii.affine, os.path.join(out_nii, f"{stem}_lf_clean.nii.gz"))
            _save_nifti(changed, nii.affine, os.path.join(out_nii, f"{stem}_lf_with_{args.test_name}.nii.gz"))
            _save_points_preview(
                vol,
                points,
                z_show=z_click,
                out_png=os.path.join(out_png, f"{stem}_{args.test_name}_click_points.png"),
                title=f"{subject_id} {args.test_name} click points",
                display_low_percentile=args.display_low_percentile,
                display_high_percentile=args.display_high_percentile,
                display_gamma=args.display_gamma,
            )

            if synth_clean is not None and synth_changed is not None:
                _save_nifti(synth_clean, nii.affine, os.path.join(out_nii, f"{stem}_synth_without.nii.gz"))
                _save_nifti(synth_changed, nii.affine, os.path.join(out_nii, f"{stem}_synth_with_{args.test_name}.nii.gz"))
                _save_with_without_multislice(
                    low_clean=vol,
                    synth_clean=synth_clean,
                    low_changed=changed,
                    synth_changed=synth_changed,
                    out_png=final_png,
                    ncols=max(1, args.ncols),
                    display_low_percentile=args.display_low_percentile,
                    display_high_percentile=args.display_high_percentile,
                    display_gamma=args.display_gamma,
                )

                mean_abs_diff = float(np.mean(np.abs(synth_changed - synth_clean)))
                max_abs_diff = float(np.max(np.abs(synth_changed - synth_clean)))
            else:
                mean_abs_diff = float("nan")
                max_abs_diff = float("nan")

            summary_rows.append(
                {
                    "subject": subject_id,
                    "volume": os.path.basename(nii_path),
                    "test_name": args.test_name,
                    "lesion_size": args.lesion_size,
                    "num_clicked_points": len(clicked_points),
                    "num_applied_points": len(points),
                    "mean_abs_synth_diff": mean_abs_diff,
                    "max_abs_synth_diff": max_abs_diff,
                    "case_root": case_root,
                }
            )
            total_cases += 1
            print(f"[DONE] Saved outputs in: {case_root}")

    summary_csv = os.path.join(args.output_dir, f"summary_{args.test_name}.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "subject",
                "volume",
                "test_name",
                "lesion_size",
                "num_clicked_points",
                "num_applied_points",
                "mean_abs_synth_diff",
                "max_abs_synth_diff",
                "case_root",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    print("\n========== COMPLETE ==========")
    print(f"Processed cases: {total_cases}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Output root: {args.output_dir}")


if __name__ == "__main__":
    main()
