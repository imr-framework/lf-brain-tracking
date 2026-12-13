#!/usr/bin/env python3
"""
Publish 5-row with/without lesion comparison PNGs from saved lesion-test NIfTI files.

Example:
  /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
    src_simulated/test_scripts_DA/display_lesion.py \
    niv_results/evaluate_lesion_test_bias_field
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


# ============================== Top-level parameters ==============================
DEFAULT_NCOLS = 7
PRINT_SLICE_START = 14
PRINT_SLICE_END = 20
DEFAULT_SLICE_START = PRINT_SLICE_START
DEFAULT_SLICE_END = PRINT_SLICE_END
DEFAULT_DPI = 240
DEFAULT_FIGURE_WIDTH_PER_SLICE = 2.8
DEFAULT_FIGURE_HEIGHT = 12.6

DEFAULT_OUTPUT_MIN = 0.0
DEFAULT_OUTPUT_MAX = 255.0
DEFAULT_IMSHOW_MIN = 0.0
DEFAULT_IMSHOW_MAX = 355.0

DEFAULT_FIXED_MIN = -1.0
DEFAULT_FIXED_MAX = 1.0
DEFAULT_SCALE_MODE = "fixed"

ZERO_VERTICAL_SPACING = 0.0
ZERO_HORIZONTAL_SPACING = 0.0

ROW_TITLES = [
    "Without (LF input)",
    "Without -> Synthesized",
    "With change (LF input)",
    "With change -> Synthesized",
    "|Synth(with)-Synth(without)|",
]
# ================================================================================


def load_nifti(path: Path) -> np.ndarray:
    volume = np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32), dtype=np.float32)
    if volume.ndim == 4:
        volume = np.squeeze(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got {volume.shape}: {path}")
    return volume


def percentile_scale_pair(clean: np.ndarray, changed: np.ndarray, low: float, high: float,
                          output_min: float, output_max: float):
    combined = np.concatenate([np.asarray(clean).ravel(), np.asarray(changed).ravel()])
    p_low, p_high = np.percentile(combined, [low, high])
    if p_high - p_low < 1e-8:
        p_low = float(combined.min())
        p_high = float(combined.max())
    if p_high - p_low < 1e-8:
        return (
            np.zeros_like(clean, dtype=np.uint8),
            np.zeros_like(changed, dtype=np.uint8),
        )

    clean_scaled = np.clip((clean - p_low) / (p_high - p_low), 0.0, 1.0)
    changed_scaled = np.clip((changed - p_low) / (p_high - p_low), 0.0, 1.0)
    clean_u8 = np.rint(
        clean_scaled * (output_max - output_min) + output_min
    ).clip(output_min, output_max).astype(np.uint8)
    changed_u8 = np.rint(
        changed_scaled * (output_max - output_min) + output_min
    ).clip(output_min, output_max).astype(np.uint8)
    return clean_u8, changed_u8


def fixed_scale_pair(clean: np.ndarray, changed: np.ndarray, low: float, high: float,
                     output_min: float, output_max: float):
    span = output_max - output_min
    clean_scaled = np.clip((clean - low) / (high - low), 0.0, 1.0)
    changed_scaled = np.clip((changed - low) / (high - low), 0.0, 1.0)
    return (
        np.rint(clean_scaled * span + output_min).clip(output_min, output_max).astype(np.uint8),
        np.rint(changed_scaled * span + output_min).clip(output_min, output_max).astype(np.uint8),
    )


def scale_volume_pair(clean: np.ndarray, changed: np.ndarray, args):
    if args.scale_mode == "fixed":
        if args.fixed_min is None or args.fixed_max is None:
            raise ValueError("--fixed-min and --fixed-max are required for --scale-mode fixed")
        return fixed_scale_pair(
            clean, changed, args.fixed_min, args.fixed_max,
            args.output_min, args.output_max,
        )
    return percentile_scale_pair(
        clean, changed,
        getattr(args, "low_percentile", 1.0),
        getattr(args, "high_percentile", 99.0),
        args.output_min, args.output_max,
    )


def find_volume_files(nii_dir: Path):
    found = []
    for test_dir in sorted([p for p in nii_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
        test_name = test_dir.name
        for low_path in sorted(test_dir.glob("*_lowfield.nii.gz")):
            stem = low_path.name[:-len("_lowfield.nii.gz")]
            clean_synth = test_dir / f"{stem}_clean_synth.nii.gz"
            changed_lf = test_dir / f"{stem}_lesion_input.nii.gz"
            changed_synth = test_dir / f"{stem}_{test_name}.nii.gz"
            required = [clean_synth, changed_lf, changed_synth]
            if all(p.exists() for p in required):
                found.append({
                    "test_name": test_name,
                    "stem": stem,
                    "lowfield": low_path,
                    "clean_synth": clean_synth,
                    "changed_lf": changed_lf,
                    "changed_synth": changed_synth,
                })
    return found


def prepare_shared_folder_scale(records, args):
    """Set one shared fixed display scale for every record in the folder."""
    if args.scale_mode == "fixed":
        print(
            f"[SCALE] Fixed shared range: {args.fixed_min:.6g} to {args.fixed_max:.6g}"
        )
        return

    samples = []
    for record in records:
        for key in ("lowfield", "clean_synth", "changed_lf", "changed_synth"):
            values = load_nifti(record[key]).reshape(-1)
            stride = max(1, values.size // 50000)
            samples.append(values[::stride])

    combined = np.concatenate(samples).astype(np.float32)
    p_low, p_high = np.percentile(
        combined,
        [
            getattr(args, "low_percentile", 1.0),
            getattr(args, "high_percentile", 99.0),
        ],
    )
    if p_high - p_low < 1e-8:
        p_low = float(combined.min())
        p_high = float(combined.max())
    args.fixed_min = float(p_low)
    args.fixed_max = float(p_high)
    args.scale_mode = "fixed"
    print(
        f"[SCALE] Shared folder percentile range "
        f"({getattr(args, 'low_percentile', 1.0):g}-"
        f"{getattr(args, 'high_percentile', 99.0):g}): "
        f"{args.fixed_min:.6g} to {args.fixed_max:.6g}"
    )


def resolve_slice_ids(depth: int, ncols: int, start: int | None, end: int | None):
    if start is not None and end is not None:
        start = max(0, start)
        end = min(depth - 1, end)
        if end < start:
            raise ValueError(f"Invalid slice range {start}..{end}")
        return list(range(start, end + 1))
    if start is not None:
        start = max(0, start)
        return list(range(start, min(depth, start + ncols)))
    if end is not None:
        end = min(depth - 1, end)
        start = max(0, end - ncols + 1)
        return list(range(start, end + 1))

    mid = depth // 2
    half = ncols // 2
    slice_start = max(mid - half, 0)
    slice_start = min(slice_start, max(depth - ncols, 0))
    return list(range(slice_start, min(slice_start + ncols, depth)))


def publish_comparison(record: dict, subject_dir: Path, args):
    low_clean = load_nifti(record["lowfield"])
    syn_clean = load_nifti(record["clean_synth"])
    low_changed = load_nifti(record["changed_lf"])
    syn_changed = load_nifti(record["changed_synth"])

    volumes = [low_clean, syn_clean, low_changed, syn_changed]
    if any(v.shape != low_clean.shape for v in volumes):
        raise ValueError(
            f"Inconsistent shapes for {record['stem']}: "
            + ", ".join(str(v.shape) for v in volumes)
        )

    depth = low_clean.shape[2]
    slice_ids = resolve_slice_ids(depth, args.ncols, args.slice_start, args.slice_end)

    low_clean_u8, low_changed_u8 = scale_volume_pair(low_clean, low_changed, args)
    syn_clean_u8, syn_changed_u8 = scale_volume_pair(syn_clean, syn_changed, args)

    diff_map = np.abs(
        syn_changed_u8.astype(np.int16) - syn_clean_u8.astype(np.int16)
    ).astype(np.float32)
    diff_max = float(diff_map.max())
    diff_map = diff_map / diff_max if diff_max > 1e-8 else np.zeros_like(diff_map)
    diff_map = np.rint(diff_map * args.output_max).clip(
        args.output_min, args.output_max
    ).astype(np.uint8)

    fig, axes = plt.subplots(
        5,
        len(slice_ids),
        figsize=(args.figure_width * len(slice_ids), args.figure_height),
        dpi=args.dpi,
    )
    if len(slice_ids) == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]], [axes[3]], [axes[4]]])

    display_volumes = [
        low_clean_u8,
        syn_clean_u8,
        low_changed_u8,
        syn_changed_u8,
        diff_map,
    ]

    for row in range(5):
        for col, slice_id in enumerate(slice_ids):
            ax = axes[row, col]
            ax.imshow(
                display_volumes[row][:, :, slice_id],
                cmap="hot" if row == 4 else "gray",
                vmin=args.imshow_min,
                vmax=args.imshow_max,
                interpolation="nearest",
            )
            ax.axis("off")
            if row == 0:
                ax.set_title(f"z={slice_id}", fontsize=args.title_fontsize)
        axes[row, 0].set_ylabel(ROW_TITLES[row], fontsize=args.row_label_fontsize)

    fig.subplots_adjust(
        wspace=ZERO_HORIZONTAL_SPACING,
        hspace=ZERO_VERTICAL_SPACING,
    )
    fig.tight_layout(pad=args.tight_padding)

    publish_dir = subject_dir / "publish_png"
    publish_dir.mkdir(parents=True, exist_ok=True)
    out_path = publish_dir / f"{record['stem']}_{record['test_name']}_final.png"
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight", pad_inches=args.pad_inches)
    plt.close(fig)
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate publish-ready with/without PNGs from lesion-test NIfTI folders"
    )
    parser.add_argument(
        "input_folder",
        nargs="?",
        default="niv_results/evaluate_lesion_test_bias_field",
        help="Test output root containing subject folders",
    )
    parser.add_argument("--ncols", type=int, default=DEFAULT_NCOLS)
    parser.add_argument("--slice-start", type=int, default=DEFAULT_SLICE_START)
    parser.add_argument("--slice-end", type=int, default=DEFAULT_SLICE_END)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--figure-width", type=float, default=DEFAULT_FIGURE_WIDTH_PER_SLICE)
    parser.add_argument("--figure-height", type=float, default=DEFAULT_FIGURE_HEIGHT)
    parser.add_argument("--title-fontsize", type=float, default=9.0)
    parser.add_argument("--row-label-fontsize", type=float, default=11.0)
    parser.add_argument("--tight-padding", type=float, default=0.5)
    parser.add_argument("--pad-inches", type=float, default=0.05)
    parser.add_argument("--output-min", type=float, default=DEFAULT_OUTPUT_MIN)
    parser.add_argument("--output-max", type=float, default=DEFAULT_OUTPUT_MAX)
    parser.add_argument("--imshow-min", type=float, default=DEFAULT_IMSHOW_MIN)
    parser.add_argument("--imshow-max", type=float, default=DEFAULT_IMSHOW_MAX)
    parser.add_argument(
        "--scale-mode",
        choices=["percentile", "fixed"],
        default=DEFAULT_SCALE_MODE,
    )
    parser.add_argument("--fixed-min", type=float, default=DEFAULT_FIXED_MIN)
    parser.add_argument("--fixed-max", type=float, default=DEFAULT_FIXED_MAX)
    parser.add_argument(
        "--subjects",
        default="all",
        help="All or comma/space separated numeric subject ids",
    )
    parser.add_argument(
        "--test-name",
        default=None,
        help="Optional test directory name to publish",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_min < 0 or args.output_max > 255 or args.output_max <= args.output_min:
        raise ValueError("--output-min/--output-max must define a range inside 0..255")
    if args.imshow_min < 0 or args.imshow_max <= args.imshow_min:
        raise ValueError("--imshow-min/--imshow-max must define a positive display range")

    input_folder = Path(args.input_folder).expanduser().resolve()
    if not input_folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    numeric_subject_dirs = sorted(
        [
            p for p in input_folder.iterdir()
            if p.is_dir() and p.name.isdigit()
        ],
        key=lambda p: int(p.name),
    )

    if args.subjects.strip().lower() not in {"all", "*"}:
        requested = [
            p.strip()
            for p in re.split(r"[,\s]+", args.subjects)
            if p.strip()
        ]
        numeric_subject_dirs = [
            p for p in numeric_subject_dirs if p.name in requested
        ]

    if not numeric_subject_dirs:
        raise ValueError("No numeric subject folders found")

    all_records = []
    for subject_dir in numeric_subject_dirs:
        nii_dir = subject_dir / "nii"
        if not nii_dir.is_dir():
            continue
        records = find_volume_files(nii_dir)
        if args.test_name:
            records = [r for r in records if r["test_name"] == args.test_name]
        all_records.extend((subject_dir, record) for record in records)

    if not all_records:
        raise ValueError("No matching lowfield/synthesis NIfTI sets found")

    prepare_shared_folder_scale(
        [record for _subject_dir, record in all_records],
        args,
    )

    published = []
    for subject_dir, record in all_records:
        out_path = publish_comparison(record, subject_dir, args)
        published.append(out_path)
        print(f"[SAVED] {out_path}")

    print(f"\nPublished {len(published)} final PNGs")


if __name__ == "__main__":
    main()
