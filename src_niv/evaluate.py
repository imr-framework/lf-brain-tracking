"""Evaluate a trained SRR model on LF/HF subject-day volumes."""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.models import load_model

sys.path.insert(0, "./")
sys.path.append("./data_read_code")

from src_niv.prep_lf import register_to_hf
from src_niv.utils import (
    load_and_preprocess_hf,
    load_and_preprocess_lf,
)


DEFAULT_SUBJECTS = ["26184", "59081", "59228"]
DEFAULT_DAYS = [1, 2, 3, 4, 5]
DEFAULT_SUPERVISED_ROOT = "niv_results/supervised_training"


def normalize_unit_range(volume):
    volume = np.asarray(volume, dtype=np.float32)
    volume_min = float(np.min(volume))
    volume_max = float(np.max(volume))
    if volume_max - volume_min > 1e-6:
        volume = (volume - volume_min) / (volume_max - volume_min)
    else:
        volume = np.zeros_like(volume, dtype=np.float32)
    return np.clip(volume, 0.0, 1.0).astype(np.float32)


def fit_volume_shape(volume, target_shape=(32, 128, 128)):
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")

    result = np.zeros(target_shape, dtype=np.float32)
    copy_shape = tuple(
        min(volume.shape[index], target_shape[index])
        for index in range(3)
    )
    source_starts = tuple((volume.shape[index] - copy_shape[index]) // 2 for index in range(3))
    target_starts = tuple((target_shape[index] - copy_shape[index]) // 2 for index in range(3))
    source_slices = tuple(
        slice(source_starts[index], source_starts[index] + copy_shape[index])
        for index in range(3)
    )
    target_slices = tuple(
        slice(target_starts[index], target_starts[index] + copy_shape[index])
        for index in range(3)
    )
    result[target_slices] = volume[source_slices]
    return result


def resolve_model(model_argument):
    model_path = Path(model_argument)
    if model_path.is_file():
        return model_path
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    candidates = sorted(model_path.rglob("*model_checkpoint_final_day*.keras"))
    if not candidates:
        candidates = sorted(model_path.rglob("*model_checkpoint*.keras"))
    if not candidates:
        candidates = sorted(model_path.rglob("*.keras"))
    if not candidates:
        raise FileNotFoundError(f"No .keras model found under: {model_path}")
    return candidates[0]


def discover_supervised_variant_models(supervised_root):
    root = Path(supervised_root)
    if not root.exists():
        raise FileNotFoundError(f"Supervised root not found: {root}")

    variants = []
    for variant_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        checkpoints = sorted(variant_dir.rglob("*.keras"))
        if not checkpoints:
            continue

        final_candidates = [ckpt for ckpt in checkpoints if "final" in ckpt.name.lower()]
        if final_candidates:
            selected = sorted(final_candidates)[0]
        else:
            selected = sorted(checkpoints)[-1]

        variants.append({
            "variant": variant_dir.name,
            "model_path": selected,
        })

    if not variants:
        raise FileNotFoundError(f"No .keras models discovered under: {root}")
    return variants


def save_nii(path, volume):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(volume, dtype=np.float32), affine=np.eye(4)), str(path))


def save_comparison(output_dir, subject, day, lf_volume, hf_volume, pred_volume):
    slice_indices = np.linspace(0, hf_volume.shape[0] - 1, min(12, hf_volume.shape[0]), dtype=int)
    fig, axes = plt.subplots(3, len(slice_indices), figsize=(2.2 * len(slice_indices), 7))
    if len(slice_indices) == 1:
        axes = np.asarray(axes).reshape(3, 1)

    for column, slice_index in enumerate(slice_indices):
        axes[0, column].imshow(np.rot90(hf_volume[slice_index]), cmap="gray")
        axes[1, column].imshow(np.rot90(lf_volume[slice_index]), cmap="gray")
        axes[2, column].imshow(np.rot90(pred_volume[slice_index]), cmap="gray")
        axes[0, column].set_title(f"Slice {slice_index}", fontsize=8)
        for row in range(3):
            axes[row, column].axis("off")

    axes[0, 0].set_ylabel("HF reference", fontsize=10)
    axes[1, 0].set_ylabel("LF input", fontsize=10)
    axes[2, 0].set_ylabel("Prediction", fontsize=10)
    fig.suptitle(f"Subject {subject}, day {day}", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    figure_path = Path(output_dir) / f"subject_{subject}_day_{day}_comparison.png"
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return figure_path


def evaluate_volume(model, lf_volume, hf_day1=None, model_case="single_encoder_unet", target_shape=(32, 128, 128)):
    lf_volume = fit_volume_shape(lf_volume, target_shape)
    model_input = lf_volume[np.newaxis, ..., np.newaxis]
    if model_case == "single_encoder_unet":
        prediction = np.asarray(model.predict(model_input, verbose=0))
    elif model_case == "dual_encoder_unet":
        if hf_day1 is None:
            raise ValueError("Dual encoder evaluation requires the day-1 HF volume")
        hf_day1 = fit_volume_shape(hf_day1, target_shape)
        hf_day1_input = hf_day1[np.newaxis, ..., np.newaxis]
        prediction = np.asarray(model.predict([model_input, hf_day1_input], verbose=0))
    else:
        raise ValueError(f"Unsupported model case: {model_case}")
    prediction = np.squeeze(prediction)
    prediction = fit_volume_shape(prediction, target_shape)
    return lf_volume, np.clip(prediction, 0.0, 1.0).astype(np.float32)


def volume_metrics(hf_volume, pred_volume):
    hf_volume = np.asarray(hf_volume, dtype=np.float32)
    pred_volume = np.asarray(pred_volume, dtype=np.float32)
    data_range = float(np.ptp(hf_volume))
    if data_range <= 0:
        data_range = 1.0

    psnr_value = peak_signal_noise_ratio(hf_volume, pred_volume, data_range=data_range)
    ssim_value = structural_similarity(
        hf_volume,
        pred_volume,
        data_range=data_range,
        win_size=7 if min(hf_volume.shape) >= 7 else 3,
    )
    mse_value = mean_squared_error(hf_volume, pred_volume)
    mae_value = float(np.mean(np.abs(hf_volume - pred_volume)))
    rmse_value = float(np.sqrt(mse_value))
    return psnr_value, ssim_value, mse_value, mae_value, rmse_value


def volume_to_fid_images(volume):
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume for FID, got {volume.shape}")

    # Expected input is in [0,1] after normalization in this evaluator.
    slices = []
    for slice_index in range(volume.shape[0]):
        image_2d = np.clip(volume[slice_index], 0.0, 1.0)
        image_2d = (image_2d * 255.0).astype(np.float32)
        image_rgb = np.repeat(image_2d[..., None], 3, axis=-1)
        slices.append(image_rgb)

    batch = np.stack(slices, axis=0)
    batch = tf.image.resize(batch, (299, 299)).numpy().astype(np.float32)
    batch = preprocess_input(batch)
    return batch


def compute_fid_from_features(features_real, features_fake):
    if features_real.shape[0] < 2 or features_fake.shape[0] < 2:
        return float("nan")

    mu_real = np.mean(features_real, axis=0)
    mu_fake = np.mean(features_fake, axis=0)
    sigma_real = np.cov(features_real, rowvar=False)
    sigma_fake = np.cov(features_fake, rowvar=False)

    mean_diff = mu_real - mu_fake
    covmean = sqrtm(sigma_real.dot(sigma_fake))
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid_value = mean_diff.dot(mean_diff) + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
    return float(np.real(fid_value))


def compute_dataset_fid(real_volumes, pred_volumes, inception_model):
    if not real_volumes or not pred_volumes:
        return float("nan")

    real_images = np.concatenate([volume_to_fid_images(volume) for volume in real_volumes], axis=0)
    pred_images = np.concatenate([volume_to_fid_images(volume) for volume in pred_volumes], axis=0)

    real_features = inception_model.predict(real_images, batch_size=32, verbose=0)
    pred_features = inception_model.predict(pred_images, batch_size=32, verbose=0)
    return compute_fid_from_features(real_features, pred_features)


def evaluate_single_model(
    model,
    model_path,
    output_root,
    subjects,
    days,
    model_case,
    no_register,
    no_visualization,
    inception_model,
):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    results = []
    failures = []
    real_volumes_for_fid = []
    pred_volumes_for_fid = []

    for subject in subjects:
        for day in days:
            try:
                hf_volume = load_and_preprocess_hf(subject, day_idx=day, visualize=False)
                lf_volume = load_and_preprocess_lf(subject, day_idx=day, visualize=False)

                hf_day1 = None
                if model_case == "dual_encoder_unet":
                    hf_day1 = normalize_unit_range(
                        load_and_preprocess_hf(subject, day_idx=1, visualize=False)
                    )
                    hf_day1 = fit_volume_shape(hf_day1)

                hf_volume = normalize_unit_range(hf_volume)
                lf_volume = normalize_unit_range(lf_volume)

                if not no_register:
                    lf_volume = normalize_unit_range(register_to_hf(lf_volume, hf_volume))

                hf_volume = fit_volume_shape(hf_volume)
                lf_volume = fit_volume_shape(lf_volume)
                lf_volume, pred_volume = evaluate_volume(
                    model,
                    lf_volume,
                    hf_day1=hf_day1,
                    model_case=model_case,
                )

                psnr_value, ssim_value, mse_value, mae_value, rmse_value = volume_metrics(
                    hf_volume, pred_volume
                )

                subject_output = output_root / subject / f"day_{day}"
                subject_output.mkdir(parents=True, exist_ok=True)
                save_nii(subject_output / "LF_input.nii.gz", lf_volume)
                save_nii(subject_output / "HF_reference.nii.gz", hf_volume)
                save_nii(subject_output / "predicted_HF.nii.gz", pred_volume)

                comparison_path = None
                if not no_visualization:
                    comparison_path = save_comparison(
                        subject_output,
                        subject,
                        day,
                        lf_volume,
                        hf_volume,
                        pred_volume,
                    )

                real_volumes_for_fid.append(hf_volume)
                pred_volumes_for_fid.append(pred_volume)

                row = {
                    "subject": subject,
                    "day": day,
                    "PSNR": float(psnr_value),
                    "SSIM": float(ssim_value),
                    "MSE": float(mse_value),
                    "MAE": mae_value,
                    "RMSE": rmse_value,
                    "LF_min": float(lf_volume.min()),
                    "LF_max": float(lf_volume.max()),
                    "HF_min": float(hf_volume.min()),
                    "HF_max": float(hf_volume.max()),
                    "prediction_min": float(pred_volume.min()),
                    "prediction_max": float(pred_volume.max()),
                    "LF_output": str(subject_output / "LF_input.nii.gz"),
                    "HF_output": str(subject_output / "HF_reference.nii.gz"),
                    "prediction_output": str(subject_output / "predicted_HF.nii.gz"),
                    "comparison_output": str(comparison_path) if comparison_path else None,
                }
                results.append(row)
                print(
                    f"[{output_root.name}] Subject {subject}, day {day}: "
                    f"PSNR={psnr_value:.3f} dB, SSIM={ssim_value:.4f}, MSE={mse_value:.6f}"
                )
            except Exception as exc:
                failures.append({"subject": subject, "day": day, "error": str(exc)})
                print(
                    f"[{output_root.name}] Subject {subject}, day {day}: FAILED: {exc}",
                    file=sys.stderr,
                )

    frame = pd.DataFrame(results)
    metrics_path = output_root / "evaluation_metrics.csv"
    metrics_json_path = output_root / "evaluation_metrics.json"
    mean_metrics_path = output_root / "evaluation_mean_metrics.csv"

    metric_names = ["PSNR", "SSIM", "MSE", "MAE", "RMSE"]
    frame.to_csv(metrics_path, index=False)

    summary_rows = []
    if not frame.empty:
        for subject in subjects:
            subject_frame = frame[frame["subject"] == subject]
            if subject_frame.empty:
                continue
            row = {"scope": "subject", "subject": subject, "evaluated": int(len(subject_frame))}
            for metric in metric_names:
                row[f"{metric}_mean"] = float(subject_frame[metric].mean())
                row[f"{metric}_std"] = float(subject_frame[metric].std(ddof=1)) if len(subject_frame) > 1 else 0.0
            summary_rows.append(row)

        overall_row = {"scope": "all_subjects", "subject": "all", "evaluated": int(len(frame))}
        for metric in metric_names:
            overall_row[f"{metric}_mean"] = float(frame[metric].mean())
            overall_row[f"{metric}_std"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else 0.0
        summary_rows.append(overall_row)

    pd.DataFrame(summary_rows).to_csv(mean_metrics_path, index=False)

    fid_value = compute_dataset_fid(real_volumes_for_fid, pred_volumes_for_fid, inception_model)

    report = {
        "model": str(model_path),
        "evaluated": int(len(results)),
        "failures": failures,
        "fid": fid_value,
        "mean_metrics_csv": str(mean_metrics_path),
    }
    with metrics_json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    aggregate = {
        "evaluated": int(len(results)),
        "failures": int(len(failures)),
        "PSNR_mean": float(frame["PSNR"].mean()) if not frame.empty else float("nan"),
        "SSIM_mean": float(frame["SSIM"].mean()) if not frame.empty else float("nan"),
        "MSE_mean": float(frame["MSE"].mean()) if not frame.empty else float("nan"),
        "MAE_mean": float(frame["MAE"].mean()) if not frame.empty else float("nan"),
        "RMSE_mean": float(frame["RMSE"].mean()) if not frame.empty else float("nan"),
        "FID": float(fid_value),
        "metrics_csv": str(metrics_path),
        "metrics_json": str(metrics_json_path),
        "mean_metrics_csv": str(mean_metrics_path),
    }
    return aggregate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SRR model across subjects and days")
    parser.add_argument(
        "--model",
        default="niv_results/supervised_training/residual_srr_unet5_subjects_500_d1_2/59877/residual_srr_unet5_subjects_500_d1_2_model_checkpoint_final_day1.keras",
        help="A .keras file or directory containing the model",
    )
    parser.add_argument(
        "--all-variants",
        action="store_true",
        help="Evaluate all supervised variants discovered under --supervised-root",
    )
    parser.add_argument(
        "--supervised-root",
        default=DEFAULT_SUPERVISED_ROOT,
        help="Root folder containing supervised variant subdirectories",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=DEFAULT_SUBJECTS,
        help="Subjects to evaluate",
    )
    parser.add_argument(
        "--days",
        nargs="+",
        type=int,
        default=DEFAULT_DAYS,
        help="Days to evaluate",
    )
    parser.add_argument(
        "--output",
        default="niv_results/evaluate_supervised",
        help="Root output directory",
    )
    parser.add_argument(
        "--model-case",
        choices=["single_encoder_unet", "dual_encoder_unet"],
        default="single_encoder_unet",
        help="Model input type",
    )
    parser.add_argument("--no-register", action="store_true", help="Disable LF-to-HF registration")
    parser.add_argument("--no-visualization", action="store_true", help="Do not save comparison PNG files")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        from keras import config
        config.enable_unsafe_deserialization()
    except (ImportError, AttributeError):
        pass

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    inception_model = InceptionV3(include_top=False, pooling="avg", input_shape=(299, 299, 3))

    if args.all_variants:
        variants = discover_supervised_variant_models(args.supervised_root)
        variant_rows = []

        for variant in variants:
            variant_name = variant["variant"]
            model_path = variant["model_path"]
            variant_output = output_root / variant_name

            model = load_model(model_path, compile=False)
            print(f"\n[VARIANT] {variant_name} -> {model_path}")

            aggregate = evaluate_single_model(
                model=model,
                model_path=model_path,
                output_root=variant_output,
                subjects=args.subjects,
                days=args.days,
                model_case=args.model_case,
                no_register=args.no_register,
                no_visualization=args.no_visualization,
                inception_model=inception_model,
            )

            aggregate.update({
                "variant": variant_name,
                "model": str(model_path),
            })
            variant_rows.append(aggregate)

        variant_frame = pd.DataFrame(variant_rows)

        # Composite ranking: higher PSNR/SSIM and lower MSE/FID are better.
        def zscore(series):
            std = float(series.std(ddof=0))
            if std <= 1e-12:
                return pd.Series(np.zeros(len(series)), index=series.index)
            return (series - float(series.mean())) / std

        variant_frame["z_PSNR"] = zscore(variant_frame["PSNR_mean"])
        variant_frame["z_SSIM"] = zscore(variant_frame["SSIM_mean"])
        variant_frame["z_MSE"] = zscore(variant_frame["MSE_mean"])
        variant_frame["z_FID"] = zscore(variant_frame["FID"])
        variant_frame["composite_score"] = (
            variant_frame["z_PSNR"]
            + variant_frame["z_SSIM"]
            - variant_frame["z_MSE"]
            - variant_frame["z_FID"]
        )
        variant_frame = variant_frame.sort_values("composite_score", ascending=False).reset_index(drop=True)
        variant_frame["rank"] = np.arange(1, len(variant_frame) + 1)

        summary_csv = output_root / "variant_summary.csv"
        summary_json = output_root / "variant_summary.json"
        ranking_csv = output_root / "variant_ranking.csv"
        report_md = output_root / "variant_report.md"

        variant_frame.to_csv(summary_csv, index=False)
        variant_frame.to_json(summary_json, orient="records", indent=2)
        variant_frame.to_csv(ranking_csv, index=False)

        best_row = variant_frame.iloc[0]
        with report_md.open("w", encoding="utf-8") as handle:
            handle.write("# Supervised Variant Evaluation Report\n\n")
            handle.write(f"- Subjects: {args.subjects}\n")
            handle.write(f"- Days: {args.days}\n")
            handle.write(f"- Variants evaluated: {len(variant_frame)}\n\n")
            handle.write("## Recommended Variant\n\n")
            handle.write(
                f"Best overall variant by composite image-quality score: **{best_row['variant']}**\\n"
                f"(PSNR={best_row['PSNR_mean']:.4f}, SSIM={best_row['SSIM_mean']:.4f}, "
                f"MSE={best_row['MSE_mean']:.6f}, FID={best_row['FID']:.4f})\n\n"
            )
            handle.write("## Ranking\n\n")
            handle.write("| Rank | Variant | PSNR | SSIM | MSE | MAE | RMSE | FID | Composite |\n")
            handle.write("|---:|---|---:|---:|---:|---:|---:|---:|---:|\n")
            for _, row in variant_frame.iterrows():
                handle.write(
                    f"| {int(row['rank'])} | {row['variant']} | {row['PSNR_mean']:.4f} | {row['SSIM_mean']:.4f} | "
                    f"{row['MSE_mean']:.6f} | {row['MAE_mean']:.6f} | {row['RMSE_mean']:.6f} | "
                    f"{row['FID']:.4f} | {row['composite_score']:.4f} |\n"
                )

        print(f"\nVariant summary CSV: {summary_csv}")
        print(f"Variant ranking CSV: {ranking_csv}")
        print(f"Variant report: {report_md}")
        print(
            f"Best variant: {best_row['variant']} "
            f"(PSNR={best_row['PSNR_mean']:.4f}, SSIM={best_row['SSIM_mean']:.4f}, "
            f"MSE={best_row['MSE_mean']:.6f}, FID={best_row['FID']:.4f})"
        )
    else:
        model_path = resolve_model(args.model)
        model = load_model(model_path, compile=False)
        print(f"Loaded model: {model_path}")

        aggregate = evaluate_single_model(
            model=model,
            model_path=model_path,
            output_root=output_root,
            subjects=args.subjects,
            days=args.days,
            model_case=args.model_case,
            no_register=args.no_register,
            no_visualization=args.no_visualization,
            inception_model=inception_model,
        )

        print(f"\nMetrics CSV: {aggregate['metrics_csv']}")
        print(f"Report JSON: {aggregate['metrics_json']}")
        print(f"Mean metrics CSV: {aggregate['mean_metrics_csv']}")
        print(
            "All-subject mean: "
            f"PSNR={aggregate['PSNR_mean']:.6f}, SSIM={aggregate['SSIM_mean']:.6f}, "
            f"MSE={aggregate['MSE_mean']:.6f}, MAE={aggregate['MAE_mean']:.6f}, "
            f"RMSE={aggregate['RMSE_mean']:.6f}, FID={aggregate['FID']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
