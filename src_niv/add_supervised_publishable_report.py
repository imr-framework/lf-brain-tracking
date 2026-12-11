"""Generate subject-level FID and publishable summary for supervised evaluation."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input


def volume_to_images(volume):
    volume = np.asarray(volume, dtype=np.float32)
    images = []
    for slice_index in range(volume.shape[0]):
        image = np.clip(volume[slice_index], 0.0, 1.0)
        image = (image * 255.0).astype(np.float32)
        images.append(np.repeat(image[..., np.newaxis], 3, axis=-1))
    images = np.stack(images, axis=0)
    images = tf.image.resize(images, (299, 299)).numpy().astype(np.float32)
    return preprocess_input(images)


def features(volumes, model):
    images = np.concatenate([volume_to_images(volume) for volume in volumes], axis=0)
    return model.predict(images, batch_size=32, verbose=0)


def fid(real_features, pred_features):
    mu_real = np.mean(real_features, axis=0)
    mu_pred = np.mean(pred_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_pred = np.cov(pred_features, rowvar=False)
    covariance = sqrtm(sigma_real.dot(sigma_pred))
    if np.iscomplexobj(covariance):
        covariance = covariance.real
    return float(np.real(
        np.square(mu_real - mu_pred).sum()
        + np.trace(sigma_real + sigma_pred - 2.0 * covariance)
    ))


def main():
    output_dir = Path(
        "niv_results/evaluate_supervised/"
        "residual_srr_unet5_subjects_500_d1_2_first3"
    )
    frame = pd.read_csv(output_dir / "evaluation_metrics.csv")
    mean_frame = pd.read_csv(output_dir / "evaluation_mean_metrics.csv")

    real_volumes = []
    pred_volumes = []
    subject_volumes = {}
    for _, row in frame.iterrows():
        real = nib.load(row["HF_output"]).get_fdata(dtype=np.float32)
        pred = nib.load(row["prediction_output"]).get_fdata(dtype=np.float32)
        real_volumes.append(real)
        pred_volumes.append(pred)
        subject_volumes.setdefault(str(row["subject"]), {"real": [], "pred": []})
        subject_volumes[str(row["subject"])]["real"].append(real)
        subject_volumes[str(row["subject"])]["pred"].append(pred)

    inception = InceptionV3(include_top=False, pooling="avg", input_shape=(299, 299, 3))

    subject_rows = []
    for subject, volumes in subject_volumes.items():
        subject_rows.append({
            "subject": subject,
            "evaluated": len(volumes["real"]),
            "FID": fid(
                features(volumes["real"], inception),
                features(volumes["pred"], inception),
            ),
        })
    fid_subject = pd.DataFrame(subject_rows)
    fid_subject.to_csv(output_dir / "fid_metrics_by_subject.csv", index=False)

    overall_fid = fid(features(real_volumes, inception), features(pred_volumes, inception))
    json_path = output_dir / "fid_metrics.json"
    json_path.write_text(json.dumps({
        "FID_HF_vs_prediction": overall_fid,
        "subject_fid": {
            row["subject"]: row["FID"] for _, row in fid_subject.iterrows()
        },
    }, indent=2), encoding="utf-8")

    report_path = output_dir / "publication_report.md"
    subject_rows_by_name = {
        str(row["subject"]): row for _, row in mean_frame.iterrows()
        if row["scope"] == "subject"
    }
    overall = mean_frame[mean_frame["scope"] == "all_subjects"].iloc[0]

    lines = [
        "# Supervised First-Three-Visit Evaluation Report",
        "",
        "## Dataset and Model",
        "",
        "- Subjects: 26184, 59081, 59228",
        "- Days: 1, 2, 3",
        "- Evaluated volumes: 9",
        "- Best supervised variant: `residual_srr_unet5_subjects_500_d1_2`",
        "- ± values are sample standard deviations across volumes.",
        "",
        "## Overall Results",
        "",
        "| Metric | Mean +/- SD |",
        "|---|---:|",
        f"| PSNR (dB) | {overall['PSNR_mean']:.4f} +/- {overall['PSNR_std']:.4f} |",
        f"| SSIM | {overall['SSIM_mean']:.4f} +/- {overall['SSIM_std']:.4f} |",
        f"| MSE | {overall['MSE_mean']:.6f} +/- {overall['MSE_std']:.6f} |",
        f"| MAE | {overall['MAE_mean']:.6f} +/- {overall['MAE_std']:.6f} |",
        f"| RMSE | {overall['RMSE_mean']:.6f} +/- {overall['RMSE_std']:.6f} |",
        f"| FID | {overall_fid:.4f} |",
        "",
        "## Subject-Level Results",
        "",
        "| Subject | PSNR (dB) +/- SD | SSIM +/- SD | MSE +/- SD | MAE +/- SD | RMSE +/- SD | FID |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for subject in ("26184", "59081", "59228"):
        row = subject_rows_by_name[subject]
        subject_fid = fid_subject[fid_subject["subject"].astype(str) == subject]["FID"].iloc[0]
        lines.append(
            f"| {subject} "
            f"| {row['PSNR_mean']:.4f} +/- {row['PSNR_std']:.4f} "
            f"| {row['SSIM_mean']:.4f} +/- {row['SSIM_std']:.4f} "
            f"| {row['MSE_mean']:.6f} +/- {row['MSE_std']:.6f} "
            f"| {row['MAE_mean']:.6f} +/- {row['MAE_std']:.6f} "
            f"| {row['RMSE_mean']:.6f} +/- {row['RMSE_std']:.6f} "
            f"| {subject_fid:.4f} |"
        )

    lines.extend([
        "",
        "## Files",
        "",
        "- `evaluation_metrics.csv`",
        "- `evaluation_mean_metrics.csv`",
        "- `evaluation_metrics.json`",
        "- `fid_metrics_by_subject.csv`",
        "- `fid_metrics.json`",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "overall": {
            "PSNR": float(overall["PSNR_mean"]),
            "PSNR_std": float(overall["PSNR_std"]),
            "SSIM": float(overall["SSIM_mean"]),
            "SSIM_std": float(overall["SSIM_std"]),
            "MSE": float(overall["MSE_mean"]),
            "MSE_std": float(overall["MSE_std"]),
            "MAE": float(overall["MAE_mean"]),
            "MAE_std": float(overall["MAE_std"]),
            "RMSE": float(overall["RMSE_mean"]),
            "RMSE_std": float(overall["RMSE_std"]),
            "FID": overall_fid,
        },
        "subject_fid": fid_subject.to_dict("records"),
    }, indent=2))
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
