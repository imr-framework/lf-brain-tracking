"""Evaluate simulated LF-to-HF models on simulated subject/day pairs."""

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

from src_niv.metrics import psnr, ssim, mse, composite_loss


DEFAULT_SUBJECTS = ["26184", "59081", "59228"]
DEFAULT_DAYS = [1, 2, 3, 4, 5]
DEFAULT_DATA_FOLDER = "niv_raw_data/data_sim_check/59228_D43_9/train_test"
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


def pad_volume(volume, patch_size=(64, 64, 32)):
    volume = np.asarray(volume, dtype=np.float32)
    pad_width = []
    for size, patch in zip(volume.shape, patch_size):
        padding = (patch - size % patch) % patch
        pad_width.append((0, padding))
    padded = np.pad(volume, pad_width, mode="reflect")
    return padded


def predict_sliding_volume(model, volume, patch_size=(64, 64, 32), overlap=0.5):
    volume = np.asarray(volume, dtype=np.float32)
    original_shape = volume.shape
    padded = pad_volume(volume, patch_size)
    patch_h, patch_w, patch_d = patch_size
    stride_h = max(1, int(patch_h * (1 - overlap)))
    stride_w = max(1, int(patch_w * (1 - overlap)))
    stride_d = max(1, int(patch_d * (1 - overlap)))

    prediction = np.zeros_like(padded)
    weight = np.zeros_like(padded)
    for h in range(0, padded.shape[0] - patch_h + 1, stride_h):
        for w in range(0, padded.shape[1] - patch_w + 1, stride_w):
            for d in range(0, padded.shape[2] - patch_d + 1, stride_d):
                patch = padded[h:h + patch_h, w:w + patch_w, d:d + patch_d]
                pred_patch = model.predict(patch[np.newaxis, ..., np.newaxis], verbose=0)
                pred_patch = np.squeeze(pred_patch)
                prediction[h:h + patch_h, w:w + patch_w, d:d + patch_d] += pred_patch
                weight[h:h + patch_h, w:w + patch_w, d:d + patch_d] += 1

    prediction /= np.maximum(weight, 1e-8)
    prediction = prediction[:original_shape[0], :original_shape[1], :original_shape[2]]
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
    ncc = (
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
        "NCC": ncc,
    }


def resolve_model(folder, model_name, retrained=False, checkpoint=False):
    folder = Path(folder)
    if checkpoint:
        suffix = "_retrained_checkpoint.keras" if retrained else "_checkpoint.keras"
    else:
        suffix = "_retrained_final.keras" if retrained else "_final.keras"
    candidate = folder / f"{model_name}{suffix}"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Could not find {'retrained' if retrained else 'base'} model: {candidate}"
    )


def load_pair(folder, subject, day):
    path = Path(folder) / f"{subject}_day{day}_train_data.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing simulated pair: {path}")
    data = np.load(path, allow_pickle=True).item()
    lf = normalize_unit_range(data["x_train"])
    hf = normalize_unit_range(data["y_train"])
    return lf, hf


def save_nii(path, volume):
    nib.save(nib.Nifti1Image(np.asarray(volume, dtype=np.float32), np.eye(4)), str(path))


def save_comparison(output_dir, subject, day, lf, hf, synthetic):
    indices = np.linspace(0, hf.shape[2] - 1, min(12, hf.shape[2]), dtype=int)
    fig, axes = plt.subplots(3, len(indices), figsize=(2.2 * len(indices), 7))
    if len(indices) == 1:
        axes = np.asarray(axes).reshape(3, 1)
    for column, index in enumerate(indices):
        axes[0, column].imshow(np.rot90(lf[:, :, index]), cmap="gray")
        axes[1, column].imshow(np.rot90(hf[:, :, index]), cmap="gray")
        axes[2, column].imshow(np.rot90(synthetic[:, :, index]), cmap="gray")
        axes[0, column].set_title(f"Slice {index}", fontsize=8)
        for row in range(3):
            axes[row, column].axis("off")
    axes[0, 0].set_ylabel("Simulated LF", fontsize=10)
    axes[1, 0].set_ylabel("True HF", fontsize=10)
    axes[2, 0].set_ylabel("Synthetic HF", fontsize=10)
    fig.suptitle(f"Subject {subject}, day {day}", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = Path(output_dir) / f"subject_{subject}_day_{day}_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


METRICS = ["PSNR", "SSIM", "MSE", "MAE", "RMSE", "NCC"]
PREFIXES = ["LF_vs_HF", "LF_vs_synthetic", "synthetic_vs_HF"]


def flatten_summary(frame):
    rows = []
    for subject, group in frame.groupby("subject", sort=True):
        row = {"scope": "subject", "subject": str(subject), "evaluated": len(group)}
        for prefix in PREFIXES:
            for metric in METRICS:
                values = group[f"{prefix}_{metric}"]
                row[f"{prefix}_{metric}_mean"] = float(values.mean())
                row[f"{prefix}_{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                row[f"{prefix}_{metric}_median"] = float(values.median())
                row[f"{prefix}_{metric}_min"] = float(values.min())
                row[f"{prefix}_{metric}_max"] = float(values.max())
        rows.append(row)

    overall = {"scope": "all_subjects", "evaluated": len(frame)}
    for prefix in PREFIXES:
        for metric in METRICS:
            values = frame[f"{prefix}_{metric}"]
            overall[f"{prefix}_{metric}_mean"] = float(values.mean())
            overall[f"{prefix}_{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            overall[f"{prefix}_{metric}_median"] = float(values.median())
            overall[f"{prefix}_{metric}_min"] = float(values.min())
            overall[f"{prefix}_{metric}_max"] = float(values.max())
    rows.append(overall)
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate simulated LF and HF pairs")
    parser.add_argument("--subjects", nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--days", nargs="+", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--data-folder", default=DEFAULT_DATA_FOLDER)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output", default="niv_results/evaluate-physics-hf")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--checkpoint", action="store_true",
                        help="Use *_checkpoint.keras files instead of *_final.keras files")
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
                lf, hf = load_pair(args.data_folder, subject, day)
                synthetic = predict_sliding_volume(base_model, lf)
                if retrained_model is not None:
                    synthetic = predict_sliding_volume(retrained_model, synthetic)

                metrics = {
                    "LF_vs_HF": pair_metrics(hf, lf),
                    "LF_vs_synthetic": pair_metrics(lf, synthetic),
                    "synthetic_vs_HF": pair_metrics(hf, synthetic),
                }
                row = {"subject": subject, "day": day}
                for prefix in PREFIXES:
                    row.update({
                        f"{prefix}_{metric}": value
                        for metric, value in metrics[prefix].items()
                    })

                subject_dir = output_root / subject / f"day_{day}"
                subject_dir.mkdir(parents=True, exist_ok=True)
                save_nii(subject_dir / "LF_simulated.nii.gz", lf)
                save_nii(subject_dir / "HF_reference.nii.gz", hf)
                save_nii(subject_dir / "predicted_synthetic_HF.nii.gz", synthetic)
                comparison = None
                if not args.no_visualization:
                    comparison = save_comparison(subject_dir, subject, day, lf, hf, synthetic)

                row["LF_output"] = str(subject_dir / "LF_simulated.nii.gz")
                row["HF_output"] = str(subject_dir / "HF_reference.nii.gz")
                row["synthetic_output"] = str(subject_dir / "predicted_synthetic_HF.nii.gz")
                row["comparison_output"] = str(comparison) if comparison else None
                rows.append(row)
                print(
                    f"{subject} day {day}: "
                    f"Synthetic/HF PSNR={metrics['synthetic_vs_HF']['PSNR']:.3f}, "
                    f"SSIM={metrics['synthetic_vs_HF']['SSIM']:.4f}"
                )
            except Exception as exc:
                failures.append({"subject": subject, "day": day, "error": str(exc)})

    per_volume_path = output_root / "evaluation_metrics.csv"
    mean_path = output_root / "evaluation_mean_metrics.csv"
    json_path = output_root / "evaluation_metrics.json"
    frame = pd.DataFrame(rows)
    frame.to_csv(per_volume_path, index=False)
    if not frame.empty:
        flatten_summary(frame).to_csv(mean_path, index=False)
        subject_summary = {}
        for subject, group in frame.groupby("subject", sort=True):
            subject_summary[str(subject)] = {}
            for prefix in PREFIXES:
                subject_summary[str(subject)][prefix] = {}
                for metric in METRICS:
                    values = group[f"{prefix}_{metric}"]
                    subject_summary[str(subject)][prefix][metric] = {
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                        "median": float(values.median()),
                        "min": float(values.min()),
                        "max": float(values.max()),
                        "count": int(values.count()),
                    }
        overall = {}
        for prefix in PREFIXES:
            overall[prefix] = {}
            for metric in METRICS:
                values = frame[f"{prefix}_{metric}"]
                overall[prefix][metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "median": float(values.median()),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "count": int(values.count()),
                }
    else:
        pd.DataFrame().to_csv(mean_path, index=False)
        subject_summary = {}
        overall = {}

    report = {
        "data_folder": args.data_folder,
        "model_dir": args.model_dir,
        "base_model": str(base_model_path),
        "retrained_model": str(retrained_model_path) if retrained_model_path else None,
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
