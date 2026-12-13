#!/usr/bin/env python3
# Interactive lesion/change placement tool.
# Click up to 4 points on a slice, then generate multiple perturbation outputs
# (lesion insertion, deletion, cut-art, noise, local bias, mixed) centered at clicks.

import argparse
import json
import os
import re
import sys
from typing import List, Tuple

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from tensorflow.keras.models import load_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src_simulated.cyclegan_models.models import InstanceNormalization


Point3D = Tuple[int, int, int]  # (row, col, slice)


def parse_value(val, default):
    """Convert strings like '20e3' or '2.068d' safely to float."""
    try:
        if isinstance(val, str):
            val = val.replace("d", "")
            val = val.replace('"', "")
            return float(eval(val))
        return float(val)
    except Exception:
        return float(default)


def parse_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {v}")


def parse_int_list(csv_text: str) -> List[int]:
    parts = [p.strip() for p in str(csv_text).split(",") if p.strip()]
    return [int(p) for p in parts]


def expand_points_across_slices(points: List[Point3D], depth: int, z_offsets: List[int]) -> List[Point3D]:
    """Expand selected points to neighboring slices using z offsets."""
    expanded = []
    for (r, c, z0) in points:
        for dz in z_offsets:
            zz = safe_int(z0 + int(dz), 0, depth - 1)
            expanded.append((r, c, zz))

    # Keep unique points in stable order.
    unique = []
    seen = set()
    for p in expanded:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def build_context_vector(
    input_nii: str,
    params_base_path: str,
    field_strength: float = 0.05,
    scale_context: bool = True,
) -> np.ndarray:
    """
    Build context vector [TE, TR, bandwidth, etLength, field_strength] from JSON.
    Falls back to defaults if JSON is missing.
    """
    if input_nii.endswith(".nii.gz"):
        json_name = os.path.basename(input_nii[:-7] + ".json")
    elif input_nii.endswith(".nii"):
        json_name = os.path.basename(input_nii[:-4] + ".json")
    else:
        base = os.path.splitext(os.path.basename(input_nii))[0]
        json_name = base + ".json"

    json_path = os.path.join(params_base_path, json_name)

    # Defaults close to prior script behavior.
    te = 100.0
    tr = 2500.0
    bandwidth = 200.0
    et_length = 12.0

    if os.path.exists(json_path):
        with open(json_path, "r") as jf:
            params = json.load(jf)
        params = params.get("ImageScanParameters", {})

        te = parse_value(params.get("echoTime", te), te)
        tr = parse_value(params.get("repTime", tr), tr)
        bandwidth = parse_value(params.get("bandwidth", bandwidth), bandwidth)
        et_length = parse_value(params.get("etLength", et_length), et_length)
        print(f"[INFO] Loaded context JSON: {json_path}")
    else:
        print(f"[WARN] Context JSON not found, using defaults: {json_path}")

    ctx = np.array([te, tr, bandwidth, et_length, float(field_strength)], dtype=np.float32)

    if scale_context:
        # Deterministic normalization approximating the training range used in the original script.
        means = np.array([100.0, 2500.0, 200.0, 12.0], dtype=np.float32)
        stds = np.array([11.547, 288.675, 28.867, 2.309], dtype=np.float32)
        ctx_scaled = ctx.copy()
        ctx_scaled[:4] = (ctx[:4] - means) / np.maximum(stds, 1e-6)
        # Keep field-strength channel centered similar to train-time standardized constant channel.
        ctx_scaled[4] = 0.0
        ctx = ctx_scaled

    return ctx[None, :]  # (1, 5)


def normalize_for_display(
    img: np.ndarray,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Convert an image to an 8-bit 0-255 display scale."""
    img = np.asarray(img, dtype=np.float32)
    finite = np.isfinite(img)
    if not np.any(finite):
        return np.zeros_like(img, dtype=np.float32)

    values = img[finite]
    p_low, p_high = np.percentile(values, [low_percentile, high_percentile])
    p_low = float(p_low)
    p_high = float(p_high)

    if p_high - p_low < 1e-8:
        out = np.zeros_like(img, dtype=np.float32)
    else:
        out = np.clip((img - p_low) / (p_high - p_low), 0.0, 1.0)
        out = np.power(out, max(0.10, float(gamma)))
        out = np.rint(out * 255.0).astype(np.float32)

    out[~finite] = 0.0
    return out


def safe_int(v, lo, hi):
    return int(max(lo, min(hi, v)))


def collect_click_points(
    volume: np.ndarray,
    slice_idx: int,
    max_clicks: int = 4,
    display_low_percentile: float = 1.0,
    display_high_percentile: float = 99.0,
    display_gamma: float = 1.0,
) -> List[Point3D]:
    """Collect click points with contrast-controlled display normalization."""
    h, w, d = volume.shape
    slice_idx = safe_int(slice_idx, 0, d - 1)

    low = max(0.0, min(display_low_percentile, 49.0))
    high = max(low + 1.0, min(display_high_percentile, 100.0))

    img = normalize_for_display(
        volume[:, :, slice_idx],
        low_percentile=low,
        high_percentile=high,
        gamma=display_gamma,
    )

    clicks: List[Point3D] = []

    fig, ax = plt.subplots(figsize=(7, 7), dpi=140)
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=255.0)
    ax.set_title(
        f"Click up to {max_clicks} points. Press Enter to finish.\n"
        f"Slice z={slice_idx}"
    )
    ax.axis("off")

    def redraw_points():
        for i, (r, c, _z) in enumerate(clicks, start=1):
            ax.plot(c, r, marker="x", color="red", markersize=8, markeredgewidth=2)
            ax.text(c + 2, r + 2, str(i), color="yellow", fontsize=9, weight="bold")
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes != ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        if len(clicks) >= max_clicks:
            return

        col = safe_int(int(round(event.xdata)), 0, w - 1)
        row = safe_int(int(round(event.ydata)), 0, h - 1)
        clicks.append((row, col, slice_idx))
        print(f"[CLICK] #{len(clicks)} row={row}, col={col}, z={slice_idx}")

        redraw_points()

        if len(clicks) >= max_clicks:
            plt.close(fig)

    def on_key(event):
        if event.key in {"enter", "return"}:
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

    return clicks


def add_gaussian_blob(volume: np.ndarray, center: Point3D, sigma=(2.5, 2.5, 1.8), amplitude=0.14, mode="hyper"):
    h, w, d = volume.shape
    cx, cy, cz = center
    sx, sy, sz = sigma

    xx, yy, zz = np.meshgrid(np.arange(h), np.arange(w), np.arange(d), indexing="ij")
    gauss = np.exp(
        -(
            ((xx - cx) ** 2) / (2 * sx ** 2)
            + ((yy - cy) ** 2) / (2 * sy ** 2)
            + ((zz - cz) ** 2) / (2 * sz ** 2)
        )
    )

    dyn = float(np.percentile(volume, 99) - np.percentile(volume, 1))
    dyn = max(dyn, 1e-6)
    delta = amplitude * dyn * gauss

    if mode == "hyper":
        out = volume + delta
    elif mode == "hypo":
        out = volume - delta
    else:
        raise ValueError("mode must be 'hyper' or 'hypo'")

    return np.clip(out, volume.min(), volume.max())


def insert_multi_lesions(volume: np.ndarray, points: List[Point3D], mode="mixed") -> np.ndarray:
    out = volume.copy().astype(np.float32)
    for i, p in enumerate(points):
        if mode == "mixed":
            m = "hyper" if i % 2 == 0 else "hypo"
            amp = 0.13 if m == "hyper" else 0.10
        elif mode == "hyper":
            m = "hyper"
            amp = 0.13
        else:
            m = "hypo"
            amp = 0.10
        out = add_gaussian_blob(out, p, sigma=(2.4, 2.4, 1.7), amplitude=amp, mode=m)
    return out


def delete_region_shell_median(volume: np.ndarray, center: Point3D, radius=(4, 4, 2), shell_width=2):
    h, w, d = volume.shape
    cx, cy, cz = center
    rx, ry, rz = radius

    xx, yy, zz = np.meshgrid(np.arange(h), np.arange(w), np.arange(d), indexing="ij")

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

    out = volume.copy().astype(np.float32)
    fill = float(np.median(out[shell])) if np.any(shell) else float(np.median(out))
    out[lesion] = fill
    return out


def delete_regions(volume: np.ndarray, points: List[Point3D]) -> np.ndarray:
    out = volume.copy().astype(np.float32)
    for p in points:
        out = delete_region_shell_median(out, p, radius=(4, 4, 2), shell_width=2)
    return out


def apply_cut_art(volume: np.ndarray, points: List[Point3D], hole_hw=(14, 14), z_half_width=1) -> np.ndarray:
    out = volume.copy().astype(np.float32)
    h, w, d = out.shape
    hh, hw = hole_hw

    for (r, c, z0) in points:
        rs = safe_int(r - hh // 2, 0, h)
        re = safe_int(rs + hh, 0, h)
        cs = safe_int(c - hw // 2, 0, w)
        ce = safe_int(cs + hw, 0, w)
        zs = safe_int(z0 - z_half_width, 0, d)
        ze = safe_int(z0 + z_half_width + 1, 0, d)
        out[rs:re, cs:ce, zs:ze] = 0.0

    return out


def apply_noise_patches(volume: np.ndarray, points: List[Point3D], patch_size=(12, 12, 5), sigma_ratio=0.08) -> np.ndarray:
    out = volume.copy().astype(np.float32)
    h, w, d = out.shape
    ph, pw, pd = patch_size

    dyn = float(np.percentile(out, 99) - np.percentile(out, 1))
    dyn = max(dyn, 1e-6)

    for (r, c, z0) in points:
        rs = safe_int(r - ph // 2, 0, h)
        re = safe_int(rs + ph, 0, h)
        cs = safe_int(c - pw // 2, 0, w)
        ce = safe_int(cs + pw, 0, w)
        zs = safe_int(z0 - pd // 2, 0, d)
        ze = safe_int(zs + pd, 0, d)

        noise = np.random.normal(0.0, sigma_ratio * dyn, size=(re - rs, ce - cs, ze - zs)).astype(np.float32)
        out[rs:re, cs:ce, zs:ze] += noise

    return out


def apply_local_bias_bumps(volume: np.ndarray, points: List[Point3D], sigma=(10.0, 10.0, 3.0), strength=0.18) -> np.ndarray:
    out = volume.copy().astype(np.float32)
    h, w, d = out.shape
    xx, yy, zz = np.meshgrid(np.arange(h), np.arange(w), np.arange(d), indexing="ij")
    sx, sy, sz = sigma

    field = np.zeros_like(out, dtype=np.float32)
    for i, (cx, cy, cz) in enumerate(points):
        sign = 1.0 if i % 2 == 0 else -1.0
        bump = np.exp(
            -(
                ((xx - cx) ** 2) / (2 * sx ** 2)
                + ((yy - cy) ** 2) / (2 * sy ** 2)
                + ((zz - cz) ** 2) / (2 * sz ** 2)
            )
        )
        field += sign * bump

    max_abs = float(np.max(np.abs(field)))
    if max_abs > 1e-8:
        field = field / max_abs

    return out * (1.0 + strength * field)


def save_nifti(volume: np.ndarray, affine: np.ndarray, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    nib.save(nib.Nifti1Image(volume.astype(np.float32), affine), out_path)


def save_comparison_png(original: np.ndarray, changed: np.ndarray, points: List[Point3D], z_show: int, out_png: str, title: str):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    z = safe_int(z_show, 0, original.shape[2] - 1)
    o = normalize_for_display(original[:, :, z])
    c = normalize_for_display(changed[:, :, z])
    d = np.abs(c - o)
    dmax = float(np.max(d))
    if dmax > 1e-8:
        d = np.rint((d / dmax) * 255.0).astype(np.float32)
    else:
        d = np.zeros_like(d, dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), dpi=180)
    axes[0].imshow(o, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[1].imshow(c, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Changed")
    axes[2].imshow(d, cmap="hot", vmin=0, vmax=255)
    axes[2].set_title("Absolute Difference")

    for ax in axes:
        for i, (r, col, zz) in enumerate(points, start=1):
            if zz == z:
                ax.plot(col, r, marker="x", color="cyan", markersize=6, markeredgewidth=1.5)
                ax.text(col + 2, r + 2, str(i), color="yellow", fontsize=8, weight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=11)
    plt.tight_layout(pad=0.7)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def synthesize_volume_context_model(g_model, vol_3d: np.ndarray, context_vec: np.ndarray, batch_size: int = 1) -> np.ndarray:
    """Run slice-wise synthesis for context-conditioned 2D generator model."""
    if context_vec.ndim == 1:
        context_vec = context_vec[None, :]

    h, w, d = vol_3d.shape
    x = np.transpose(vol_3d, (2, 0, 1)).astype(np.float32)[..., None]  # (D,H,W,1)

    out_slices = []
    for s in range(0, d, batch_size):
        xb = x[s:s + batch_size]  # (B,H,W,1)
        cb = np.repeat(context_vec, xb.shape[0], axis=0)  # (B,C)
        yb = g_model.predict([xb, cb], verbose=0)  # (B,H,W,1)
        out_slices.append(yb)

    y = np.concatenate(out_slices, axis=0)  # (D,H,W,1)
    y = y[..., 0]  # (D,H,W)
    fake_vol = np.transpose(y, (1, 2, 0))  # (H,W,D)
    return fake_vol.astype(np.float32)


def save_synthesis_png(
    low_clean: np.ndarray,
    low_changed: np.ndarray,
    synth_clean: np.ndarray,
    synth_changed: np.ndarray,
    points: List[Point3D],
    z_show: int,
    out_png: str,
    title: str,
):
    """
    5-row synthesis comparison:
      row1: clean low-field
      row2: synth(clean)
      row3: changed low-field
      row4: synth(changed)
      row5: |synth(changed)-synth(clean)|
    """
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    z = safe_int(z_show, 0, low_clean.shape[2] - 1)

    a = normalize_for_display(low_clean[:, :, z])
    b = normalize_for_display(synth_clean[:, :, z])
    c = normalize_for_display(low_changed[:, :, z])
    d = normalize_for_display(synth_changed[:, :, z])
    diff = np.abs(d - b)
    dmax = float(np.max(diff))
    if dmax > 1e-8:
        diff = diff / dmax

    imgs = [a, b, c, d, diff]
    row_titles = [
        "Without (LF input)",
        "Without -> Synthesized",
        "With change (LF input)",
        "With change -> Synthesized",
        "|Synth(with)-Synth(without)|",
    ]

    fig, axes = plt.subplots(5, 1, figsize=(7.0, 16.0), dpi=220)
    for r in range(5):
        ax = axes[r]
        if r == 4:
            ax.imshow(imgs[r], cmap="hot", vmin=0.0, vmax=255.0)
        else:
            ax.imshow(imgs[r], cmap="gray", vmin=0.0, vmax=255.0)

        for i, (rr, cc, zz) in enumerate(points, start=1):
            if zz == z:
                ax.plot(cc, rr, marker="x", color="cyan", markersize=6, markeredgewidth=1.5)
                ax.text(cc + 2, rr + 2, str(i), color="yellow", fontsize=8, weight="bold")

        ax.set_title(row_titles[r], fontsize=10)
        ax.axis("off")

    fig.suptitle(f"{title} | z={z}", fontsize=11)
    plt.tight_layout(pad=0.7)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def build_variants(volume: np.ndarray, points: List[Point3D]):
    variants = {}
    variants["multi_lesions_mixed"] = insert_multi_lesions(volume, points, mode="mixed")
    variants["multi_lesions_hyper"] = insert_multi_lesions(volume, points, mode="hyper")
    variants["multi_lesions_hypo"] = insert_multi_lesions(volume, points, mode="hypo")
    variants["delete_regions"] = delete_regions(volume, points)
    variants["cut_art"] = apply_cut_art(volume, points, hole_hw=(14, 14), z_half_width=1)
    variants["noise_patches"] = apply_noise_patches(volume, points, patch_size=(12, 12, 5), sigma_ratio=0.08)
    variants["local_bias"] = apply_local_bias_bumps(volume, points, sigma=(10.0, 10.0, 3.0), strength=0.18)

    # Mixed stress test with all changes together.
    mix = volume.copy().astype(np.float32)
    mix = insert_multi_lesions(mix, points, mode="mixed")
    mix = apply_noise_patches(mix, points, patch_size=(10, 10, 3), sigma_ratio=0.05)
    mix = apply_local_bias_bumps(mix, points, sigma=(10.0, 10.0, 3.0), strength=0.12)
    mix = apply_cut_art(mix, points, hole_hw=(10, 10), z_half_width=0)
    variants["mixed_all_changes"] = mix

    return variants


def main():
    parser = argparse.ArgumentParser(description="Interactive click-to-place lesion/change generator")
    parser.add_argument("--input-nii", required=True, help="Input NIfTI volume path")
    parser.add_argument(
        "--output-dir",
        default="niv_results/evaluate_lesion_test/interactive_clicks",
        help="Output folder"
    )
    parser.add_argument("--slice-index", type=int, default=-1, help="Slice index to click on; -1 uses middle slice")
    parser.add_argument("--max-clicks", type=int, default=4, help="Maximum click points (default 4)")
    parser.add_argument(
        "--save-click-figure",
        type=parse_bool,
        default=True,
        help="Save a figure with selected click points"
    )
    parser.add_argument(
        "--run-synthesis",
        type=parse_bool,
        default=True,
        help="Run model synthesis for clean/changed outputs and save comparisons"
    )
    parser.add_argument(
        "--model-path",
        default="niv_results/outputs_src_cyclegan_context/cyclegan_lfmri20t1w_lfsimulated_context_500_v1/g_AtoB_000500.keras",
        help="Path to generator model (.keras) for synthesis"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for slice-wise synthesis"
    )
    parser.add_argument(
        "--context-params-base",
        default="niv_raw_data/Nipah_IRF_data/LFMRI_DATA_IRF_ALL_PARAMS_1",
        help="Folder containing per-volume JSON scan parameters"
    )
    parser.add_argument(
        "--field-strength",
        type=float,
        default=0.05,
        help="Field strength used in context vector"
    )
    parser.add_argument(
        "--scale-context",
        type=parse_bool,
        default=True,
        help="Standardize context channels before inference (true/false)"
    )
    parser.add_argument(
        "--point-slice-offsets",
        type=str,
        default="0",
        help="Comma-separated z offsets to apply each clicked point across slices (e.g. -2,-1,0,1,2)"
    )
    parser.add_argument(
        "--case-tag",
        type=str,
        default="",
        help="Optional case tag to separate outputs (e.g. case_01)"
    )

    args = parser.parse_args()

    nii = nib.load(args.input_nii)
    vol = nii.get_fdata().astype(np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {vol.shape}")

    h, w, d = vol.shape
    slice_idx = d // 2 if args.slice_index < 0 else safe_int(args.slice_index, 0, d - 1)
    max_clicks = max(1, min(int(args.max_clicks), 4))

    print(f"[INFO] Input shape: {vol.shape}")
    print(f"[INFO] Slice for click selection: {slice_idx}")
    print(f"[INFO] Max clicks: {max_clicks}")
    print(f"[INFO] Run synthesis: {args.run_synthesis}")
    z_offsets = parse_int_list(args.point_slice_offsets)
    print(f"[INFO] point-slice-offsets: {z_offsets}")

    points = collect_click_points(vol, slice_idx=slice_idx, max_clicks=max_clicks)
    if len(points) == 0:
        print("[INFO] No clicks selected. Exiting without changes.")
        return

    print(f"[INFO] Selected points: {points}")
    applied_points = expand_points_across_slices(points, depth=d, z_offsets=z_offsets)
    print(f"[INFO] Applied points (expanded): {applied_points}")

    base_name = os.path.basename(args.input_nii)
    if base_name.endswith(".nii.gz"):
        stem = base_name[:-7]
    elif base_name.endswith(".nii"):
        stem = base_name[:-4]
    else:
        stem = os.path.splitext(base_name)[0]

    if args.case_tag.strip():
        out_root = os.path.join(args.output_dir, stem, args.case_tag.strip())
    else:
        out_root = os.path.join(args.output_dir, stem)
    out_nii = os.path.join(out_root, "nii")
    out_png = os.path.join(out_root, "png")
    os.makedirs(out_nii, exist_ok=True)
    os.makedirs(out_png, exist_ok=True)

    metadata = {
        "input_nii": args.input_nii,
        "slice_index": int(slice_idx),
        "selected_points": points,
        "point_slice_offsets": z_offsets,
        "applied_points": applied_points,
        "case_tag": args.case_tag,
    }
    with open(os.path.join(out_root, "case_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Save original
    original_path = os.path.join(out_nii, f"{stem}_original.nii.gz")
    save_nifti(vol, nii.affine, original_path)

    if args.save_click_figure:
        click_png = os.path.join(out_png, f"{stem}_click_points.png")
        save_comparison_png(vol, vol, applied_points, slice_idx, click_png, title="Selected Click Points")

    variants = build_variants(vol, applied_points)

    g_model = None
    context_vec = build_context_vector(
        input_nii=args.input_nii,
        params_base_path=args.context_params_base,
        field_strength=float(args.field_strength),
        scale_context=bool(args.scale_context),
    )
    print(f"[INFO] context vector: {context_vec}")
    clean_synth = None

    if args.run_synthesis:
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Model not found: {args.model_path}")
        print(f"[INFO] Loading model: {args.model_path}")
        g_model = load_model(
            args.model_path,
            compile=False,
            custom_objects={"InstanceNormalization": InstanceNormalization},
        )
        clean_synth = synthesize_volume_context_model(
            g_model, vol, context_vec=context_vec, batch_size=max(1, args.batch_size)
        )

        clean_synth_path = os.path.join(out_nii, f"{stem}_synth_clean.nii.gz")
        save_nifti(clean_synth, nii.affine, clean_synth_path)
        print(f"[SAVED] {clean_synth_path}")

    for name, changed in variants.items():
        nii_path = os.path.join(out_nii, f"{stem}_{name}.nii.gz")
        png_path = os.path.join(out_png, f"{stem}_{name}.png")

        save_nifti(changed, nii.affine, nii_path)
        save_comparison_png(vol, changed, applied_points, slice_idx, png_path, title=name)

        print(f"[SAVED] {nii_path}")
        print(f"[SAVED] {png_path}")

        if g_model is not None:
            changed_synth = synthesize_volume_context_model(
                g_model, changed, context_vec=context_vec, batch_size=max(1, args.batch_size)
            )

            synth_nii_path = os.path.join(out_nii, f"{stem}_{name}_synth.nii.gz")
            synth_png_path = os.path.join(out_png, f"{stem}_{name}_synth_compare.png")

            save_nifti(changed_synth, nii.affine, synth_nii_path)
            save_synthesis_png(
                vol,
                changed,
                clean_synth,
                changed_synth,
                applied_points,
                slice_idx,
                synth_png_path,
                title=f"{name} synthesis",
            )

            print(f"[SAVED] {synth_nii_path}")
            print(f"[SAVED] {synth_png_path}")

    print("[DONE] Interactive lesion/change generation complete.")


if __name__ == "__main__":
    main()
