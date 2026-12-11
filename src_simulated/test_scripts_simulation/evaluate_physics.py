"""Physics-informed super-resolution evaluation for real LF/HF subjects."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from tensorflow.keras.models import load_model

sys.path.insert(0, "./")
sys.path.append("./data_read_code")

from src_niv.metrics import psnr, ssim, mse, composite_loss
from src_niv.utils import load_and_preprocess_hf, load_and_preprocess_lf


DEFAULT_SUBJECTS = ["26184", "59081", "59228"]
DEFAULT_DAYS = [1, 2, 3, 4, 5]
DEFAULT_MODEL_DIR = "niv_results/outputs_src_simulated/enhancement"
DEFAULT_MODEL_NAME = "residual_srr_unet_l2_edge_gram_matrix_loss_l2_ssim_edge"


def normalize_unit_range(volume):
    volume = np.asarray(volume, dtype=np.float32)
    value_min = float(volume.min())
    value_max = float(volume.max())
    if value_max - value_min > 1e-6:
        volume = (volume - value_min) / (value_max - value_min)
    else:
        volume = np.zeros_like(volume, dtype=np.float32)
    return np.clip(volume, 0.0, 1.0).astype(np.float32)


def fit_volume_shape(volume, target_shape=(32, 128, 128)):
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got {volume.shape}")

    result = np.zeros(target_shape, dtype=np.float32)
    copy_shape = tuple(min(volume.shape[i], target_shape[i]) for i in range(3))
    source_start = tuple((volume.shape[i] - copy_shape[i]) // 2 for i in range(3))
    target_start = tuple((target_shape[i] - copy_shape[i]) // 2 for i in range(3))
    source = tuple(slice(source_start[i], source_start[i] + copy_shape[i]) for i in range(3))
    target = tuple(slice(target_start[i], target_start[i] + copy_shape[i]) for i in range(3))
    result[target] = volume[source]
    return result


def resolve_model(folder, model_name, retrained=False, checkpoint=False):
    folder = Path(folder)
    if checkpoint:
        suffix = "_retrained_checkpoint.keras" if retrained else "_checkpoint.keras"
    else:
        suffix = "_retrained_final.keras" if retrained else "_final.keras"
    candidates = [
        folder / f"{model_name}{suffix}",
        folder / f"{model_name}_retrained_final.keras",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {'retrained' if retrained else 'base'} model in {folder}"
    )


def predict_sliding_volume(model, volume, patch_size=(64, 64, 32), overlap=0.5):
    volume = np.asarray(volume, dtype=np.float32)
    height, width, depth = volume.shape
    patch_h, patch_w, patch_d = patch_size
    stride_h = max(1, int(patch_h * (1 - overlap)))
    stride_w = max(1, int(patch_w * (1 - overlap)))
    stride_d = max(1, int(patch_d * (1 - overlap)))

    padded_h = (patch_h - height % patch_h) % patch_h
    padded_w = (patch_w - width % patch_w) % patch_w
    padded_d = (patch_d - depth % patch_d) % patch_d
    padded = np.pad(
        volume,
        ((0, padded_h), (0, padded_w), (0, padded_d)),
        mode="reflect",
    )

    prediction = np.zeros_like(padded)
    weight = np.zeros_like(padded)
    for h in range(0, padded.shape[0] - patch_h + 1, stride_h):
        for w in range(0, padded.shape[1] - patch_w + 1, stride_w):
            for d in range(0, padded.shape[2] - patch_d + 1, stride_d):
                patch = padded[h:h + patch_h, w:w + patch_w, d:d + patch_d]
                pred_patch = model.predict(
                    patch[np.newaxis, ..., np.newaxis],
                    verbose=0,
                )
                pred_patch = np.squeeze(pred_patch)
                prediction[h:h + patch_h, w:w + patch_w, d:d + patch_d] += pred_patch
                weight[h:h + patch_h, w:w + patch_w, d:d + patch_d] += 1

    prediction /= np.maximum(weight, 1e-8)
    prediction = prediction[:height, :width, :depth]
    return np.clip(prediction, 0.0, 1.0).astype(np.float32)


def pair_metrics(reference, candidate):
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    difference = candidate - reference
    mse = float(np.mean(difference ** 2))
    data_range = float(np.ptp(reference))
    if data_range <= 0:
        data_range = 1.0

    ref_flat = reference.ravel()
    cand_flat = candidate.ravel()
    pearson = (
        float(np.corrcoef(ref_flat, cand_flat)[0, 1])
        if np.std(ref_flat) > 0 and np.std(cand_flat) > 0
        else 0.0
    )
    return {
        "PSNR": float(peak_signal_noise_ratio(reference, candidate, data_range=data_range)),
        "SSIM": float(structural_similarity(
            reference,
            candidate,
            data_range=data_range,
            win_size=7 if min(reference.shape) >= 7 else 3,
        )),
        "MSE": mse,
        "MAE": float(np.mean(np.abs(difference))),
        "RMSE": float(np.sqrt(mse)),
        "NCC": pearson,
    }


def merge_metrics(lf, hf, predicted):
    return {
        "lf_vs_hf": pair_metrics(hf, lf),
        "lf_vs_synthetic": pair_metrics(lf, predicted),
        "synthetic_vs_hf": pair_metrics(hf, predicted),
    }


def save_nii(path, volume):
    nib.save(nib.Nifti1Image(np.asarray(volume, dtype=np.float32), np.eye(4)), str(path))


def save_comparison(output_dir, subject, day, lf, hf, predicted):
    indices = np.linspace(0, hf.shape[0] - 1, min(12, hf.shape[0]), dtype=int)
    fig, axes = plt.subplots(3, len(indices), figsize=(2.2 * len(indices), 7))
    if len(indices) == 1:
        axes = np.asarray(axes).reshape(3, 1)
    for column, index in enumerate(indices):
        axes[0, column].imshow(np.rot90(lf[index]), cmap="gray")
        axes[1, column].imshow(np.rot90(hf[index]), cmap="gray")
        axes[2, column].imshow(np.rot90(predicted[index]), cmap="gray")
        axes[0, column].set_title(f"Slice {index}", fontsize=8)
        for row in range(3):
            axes[row, column].axis("off")
    axes[0, 0].set_ylabel("LF input", fontsize=10)
    axes[1, 0].set_ylabel("HF reference", fontsize=10)
    axes[2, 0].set_ylabel("Synthetic HF", fontsize=10)
    fig.suptitle(f"Subject {subject}, day {day}", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = Path(output_dir) / f"subject_{subject}_day_{day}_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def metric_names():
    return ["PSNR", "SSIM", "MSE", "MAE", "RMSE", "NCC"]


def aggregate_rows(rows, prefix):
    aggregate = {}
    for metric in metric_names():
        key = f"{prefix}_{metric}"
        values = [row[key] for row in rows if key in row]
        if values:
            aggregate[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "median": float(np.median(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "count": len(values),
            }
    return aggregate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate physics-informed SRR output")
    parser.add_argument("--subjects", nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--days", nargs="+", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output", default="niv_results/evaluate-physics")
    parser.add_argument("--checkpoint", action="store_true",
                        help="Use *_checkpoint.keras files instead of *_final.keras files")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--no-visualization", action="store_true")
    return parser


def main():
    args = parse_args().parse_args()
    base_model_path = resolve_model(
        args.model_dir,
        args.model_name,
        checkpoint=args.checkpoint,
    )
    retrained_model_path = None
    custom_objects = {
        "psnr": psnr,
        "ssim": ssim,
        "mse": mse,
        "composite_loss": composite_loss,
    }
    base_model = load_model(base_model_path, custom_objects=custom_objects, compile=False)
    retrained_model = None
    if not args.base_only:
        retrained_model_path = resolve_model(
            args.model_dir,
            args.model_name,
            retrained=True,
            checkpoint=args.checkpoint,
        )
        retrained_model = load_model(
            retrained_model_path,
            custom_objects=custom_objects,
            compile=False,
        )

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []

    for subject in args.subjects:
        for day in args.days:
            try:
                lf = normalize_unit_range(
                    load_and_preprocess_lf(subject, day_idx=day, visualize=False)
                )
                hf = normalize_unit_range(
                    load_and_preprocess_hf(subject, day_idx=day, visualize=False)
                )
                if not args.no_register:
                    from src_niv.prep_lf import register_to_hf
                    lf = normalize_unit_range(register_to_hf(lf, hf))

                lf = fit_volume_shape(lf)
                hf = fit_volume_shape(hf)
                synthetic = predict_sliding_volume(base_model, lf)
                if retrained_model is not None:
                    synthetic = predict_sliding_volume(retrained_model, synthetic)
                metrics = merge_metrics(lf, hf, synthetic)

                row = {"subject": subject, "day": day}
                for prefix, values in (
                    ("LF_vs_HF", metrics["lf_vs_hf"]),
                    ("LF_vs_synthetic", metrics["lf_vs_synthetic"]),
                    ("synthetic_vs_HF", metrics["synthetic_vs_hf"]),
                ):
                    row.update({f"{prefix}_{metric}": value for metric, value in values.items()})

                subject_dir = output_root / subject / f"day_{day}"
                subject_dir.mkdir(parents=True, exist_ok=True)
                save_nii(subject_dir / "LF_input.nii.gz", lf)
                save_nii(subject_dir / "HF_reference.nii.gz", hf)
                save_nii(subject_dir / "predicted_synthetic_HF.nii.gz", synthetic)
                comparison = None
                if not args.no_visualization:
                    comparison = save_comparison(subject_dir, subject, day, lf, hf, synthetic)
                row["LF_output"] = str(subject_dir / "LF_input.nii.gz")
                row["HF_output"] = str(subject_dir / "HF_reference.nii.gz")
                row["synthetic_output"] = str(subject_dir / "predicted_synthetic_HF.nii.gz")
                row["comparison_output"] = str(comparison) if comparison else None

                rows.append(row)
                print(
                    f"{subject} day {day}: "
                    f"Synthetic/HF PSNR={metrics['synthetic_vs_hf']['PSNR']:.3f}, "
                    f"SSIM={metrics['synthetic_vs_hf']['SSIM']:.4f}"
                )
            except Exception as exc:
                failures.append({"subject": subject, "day": day, "error": str(exc)})

    per_volume_path = output_root / "evaluation_metrics.csv"
    mean_path = output_root / "evaluation_mean_metrics.csv"
    json_path = output_root / "evaluation_metrics.json"

    frame = pd.DataFrame(rows)
    frame.to_csv(per_volume_path, index=False)

    mean_rows = []
    subject_summary = {}
    if not frame.empty:
        for subject, group in frame.groupby("subject", sort=True):
            mean_row = {"scope": "subject", "subject": str(subject), "evaluated": len(group)}
            for prefix in ("LF_vs_HF", "LF_vs_synthetic", "synthetic_vs_HF"):
                for metric in metric_names():
                    values = group[f"{prefix}_{metric}"]
                    mean_row[f"{prefix}_{metric}_mean"] = float(values.mean())
                    mean_row[f"{prefix}_{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                    mean_row[f"{prefix}_{metric}_median"] = float(values.median())
                    mean_row[f"{prefix}_{metric}_min"] = float(values.min())
                    mean_row[f"{prefix}_{metric}_max"] = float(values.max())
            mean_rows.append(mean_row)
            subject_summary[str(subject)] = {
                prefix: aggregate_rows(group.to_dict("records"), prefix)
                for prefix in ("LF_vs_HF", "LF_vs_synthetic", "synthetic_vs_HF")
            }

        all_row = {"scope": "all_subjects", "evaluated": len(frame)}
        for prefix in ("LF_vs_HF", "LF_vs_synthetic", "synthetic_vs_HF"):
            for metric in metric_names():
                values = frame[f"{prefix}_{metric}"]
                all_row[f"{prefix}_{metric}_mean"] = float(values.mean())
                all_row[f"{prefix}_{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                all_row[f"{prefix}_{metric}_median"] = float(values.median())
                all_row[f"{prefix}_{metric}_min"] = float(values.min())
                all_row[f"{prefix}_{metric}_max"] = float(values.max())
        mean_rows.append(all_row)

    pd.DataFrame(mean_rows).to_csv(mean_path, index=False)
    overall = {}
    if not frame.empty:
        for prefix in ("LF_vs_HF", "LF_vs_synthetic", "synthetic_vs_HF"):
            overall[prefix] = aggregate_rows(frame.to_dict("records"), prefix)

    report = {
        "model_dir": str(args.model_dir),
        "base_model": str(base_model_path),
        "retrained_model": str(retrained_model_path),
        "subjects": args.subjects,
        "days": args.days,
        "evaluated": len(rows),
        "failures": failures,
        "overall": overall,
        "subject_summary": subject_summary,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Metrics CSV: {per_volume_path}")
    print(f"Mean metrics CSV: {mean_path}")
    print(f"Report JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
