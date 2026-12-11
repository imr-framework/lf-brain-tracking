"""Add SNR, FID, and publishable reporting to a completed simulated HF evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input


def volume_snr(volume, foreground_threshold=0.05):
    volume = np.asarray(volume, dtype=np.float32)
    foreground = volume[volume > foreground_threshold]
    background = volume[volume <= foreground_threshold]

    global_mean = float(np.mean(volume))
    global_std = float(np.std(volume))
    global_ratio = global_mean / global_std if global_std > 0 else 0.0

    foreground_mean = float(np.mean(foreground)) if foreground.size else 0.0
    background_std = float(np.std(background)) if background.size else 0.0
    foreground_ratio = foreground_mean / background_std if background_std > 0 else 0.0

    return {
        "SNR_global_ratio": global_ratio,
        "SNR_global_dB": 20.0 * np.log10(global_ratio) if global_ratio > 0 else 0.0,
        "SNR_foreground_ratio": foreground_ratio,
        "SNR_foreground_dB": 20.0 * np.log10(foreground_ratio) if foreground_ratio > 0 else 0.0,
        "foreground_mean": foreground_mean,
        "background_std": background_std,
    }


def volume_to_slices(volume):
    volume = np.asarray(volume, dtype=np.float32)
    slices = []
    for index in range(volume.shape[2]):
        image = np.clip(volume[:, :, index], 0.0, 1.0)
        image = (image * 255.0).astype(np.float32)
        image = np.repeat(image[..., np.newaxis], 3, axis=-1)
        slices.append(image)
    return np.asarray(slices, dtype=np.float32)


def extract_features(volumes, model):
    import tensorflow as tf

    batches = [volume_to_slices(volume) for volume in volumes]
    images = np.concatenate(batches, axis=0)
    images = tf.image.resize(images, (299, 299)).numpy()
    images = preprocess_input(images)
    features = model.predict(images, batch_size=32, verbose=0)
    return features


def frechet_distance(features_real, features_fake):
    if features_real.shape[0] < 2 or features_fake.shape[0] < 2:
        return float("nan")

    mu_real = np.mean(features_real, axis=0)
    mu_fake = np.mean(features_fake, axis=0)
    sigma_real = np.cov(features_real, rowvar=False)
    sigma_fake = np.cov(features_fake, rowvar=False)

    covariance_mean = sqrtm(sigma_real.dot(sigma_fake))
    if np.iscomplexobj(covariance_mean):
        covariance_mean = covariance_mean.real

    fid = np.square(mu_real - mu_fake).sum()
    fid += np.trace(sigma_real + sigma_fake - 2.0 * covariance_mean)
    return float(np.real(fid))


def aggregate(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def save_summary_figure(output_dir, overall, subject_rows):
    labels = ["Low-field", "Synthetic HF", "High-field"]
    snr_means = [
        overall["LF"]["SNR_foreground_dB"]["mean"],
        overall["synthetic_HF"]["SNR_foreground_dB"]["mean"],
        overall["HF"]["SNR_foreground_dB"]["mean"],
    ]
    psnr_values = [
        overall["LF_vs_HF"]["PSNR"]["mean"],
        overall["synthetic_vs_HF"]["PSNR"]["mean"],
        0.0,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(labels, snr_means, color=["#8fb3d9", "#7fcdbb", "#4d70a8"])
    axes[0].set_ylabel("Foreground SNR (dB)")
    axes[0].set_title("Image SNR")
    axes[0].grid(axis="y", alpha=0.25)

    comparison_labels = ["LF vs HF", "Synthetic vs HF"]
    axes[1].bar(comparison_labels, psnr_values[:2], color=["#8fb3d9", "#7fcdbb"])
    axes[1].set_ylabel("Mean PSNR (dB)")
    axes[1].set_title("Reconstruction Quality")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    path = output_dir / "publication_summary_metrics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    evaluation_dir = Path(args.evaluation_dir)
    output_dir = Path(args.output) if args.output else evaluation_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(evaluation_dir / "evaluation_metrics.csv")
    lf_volumes = []
    hf_volumes = []
    synthetic_volumes = []
    snr_rows = []

    for _, row in metrics.iterrows():
        lf = nib.load(row["LF_output"]).get_fdata(dtype=np.float32)
        hf = nib.load(row["HF_output"]).get_fdata(dtype=np.float32)
        synthetic = nib.load(row["synthetic_output"]).get_fdata(dtype=np.float32)

        lf_volumes.append(lf)
        hf_volumes.append(hf)
        synthetic_volumes.append(synthetic)

        lf_snr = volume_snr(lf)
        hf_snr = volume_snr(hf)
        synthetic_snr = volume_snr(synthetic)
        snr_rows.append({
            "subject": row["subject"],
            "day": int(row["day"]),
            **{f"LF_{key}": value for key, value in lf_snr.items()},
            **{f"HF_{key}": value for key, value in hf_snr.items()},
            **{f"synthetic_HF_{key}": value for key, value in synthetic_snr.items()},
        })

    snr = pd.DataFrame(snr_rows)
    snr.to_csv(output_dir / "snr_metrics.csv", index=False)

    model = InceptionV3(include_top=False, pooling="avg", input_shape=(299, 299, 3))
    hf_features = extract_features(hf_volumes, model)
    lf_features = extract_features(lf_volumes, model)
    synthetic_features = extract_features(synthetic_volumes, model)

    fid_rows = []
    for subject, subject_metrics in metrics.groupby("subject", sort=True):
        subject_indices = subject_metrics.index.tolist()
        fid_rows.append({
            "subject": str(subject),
            "FID_HF_vs_LF": frechet_distance(
                hf_features[np.concatenate([np.arange(i * 35, (i + 1) * 35) for i in subject_indices])],
                lf_features[np.concatenate([np.arange(i * 35, (i + 1) * 35) for i in subject_indices])],
            ),
            "FID_HF_vs_synthetic_HF": frechet_distance(
                hf_features[np.concatenate([np.arange(i * 35, (i + 1) * 35) for i in subject_indices])],
                synthetic_features[np.concatenate([np.arange(i * 35, (i + 1) * 35) for i in subject_indices])],
            ),
        })

    fid_subject = pd.DataFrame(fid_rows)
    fid_subject.to_csv(output_dir / "fid_subject_metrics.csv", index=False)

    fid = {
        "FID_HF_vs_LF": frechet_distance(hf_features, lf_features),
        "FID_HF_vs_synthetic_HF": frechet_distance(hf_features, synthetic_features),
        "FID_HF_vs_HF_self": frechet_distance(hf_features, hf_features),
    }
    (output_dir / "fid_metrics.json").write_text(json.dumps(fid, indent=2), encoding="utf-8")

    overall = {
        "LF": {
            "SNR_global_ratio": aggregate(snr["LF_SNR_global_ratio"]),
            "SNR_global_dB": aggregate(snr["LF_SNR_global_dB"]),
            "SNR_foreground_dB": aggregate(snr["LF_SNR_foreground_dB"]),
        },
        "HF": {
            "SNR_global_ratio": aggregate(snr["HF_SNR_global_ratio"]),
            "SNR_global_dB": aggregate(snr["HF_SNR_global_dB"]),
            "SNR_foreground_dB": aggregate(snr["HF_SNR_foreground_dB"]),
        },
        "synthetic_HF": {
            "SNR_global_ratio": aggregate(snr["synthetic_HF_SNR_global_ratio"]),
            "SNR_global_dB": aggregate(snr["synthetic_HF_SNR_global_dB"]),
            "SNR_foreground_dB": aggregate(snr["synthetic_HF_SNR_foreground_dB"]),
        },
        "LF_vs_HF": {
            "PSNR": aggregate(metrics["LF_vs_HF_PSNR"]),
            "SSIM": aggregate(metrics["LF_vs_HF_SSIM"]),
            "MSE": aggregate(metrics["LF_vs_HF_MSE"]),
            "MAE": aggregate(metrics["LF_vs_HF_MAE"]),
            "RMSE": aggregate(metrics["LF_vs_HF_RMSE"]),
            "NCC": aggregate(metrics["LF_vs_HF_NCC"]),
        },
        "synthetic_vs_HF": {
            "PSNR": aggregate(metrics["synthetic_vs_HF_PSNR"]),
            "SSIM": aggregate(metrics["synthetic_vs_HF_SSIM"]),
            "MSE": aggregate(metrics["synthetic_vs_HF_MSE"]),
            "MAE": aggregate(metrics["synthetic_vs_HF_MAE"]),
            "RMSE": aggregate(metrics["synthetic_vs_HF_RMSE"]),
            "NCC": aggregate(metrics["synthetic_vs_HF_NCC"]),
        },
        "LF_vs_synthetic": {
            "PSNR": aggregate(metrics["LF_vs_synthetic_PSNR"]),
            "SSIM": aggregate(metrics["LF_vs_synthetic_SSIM"]),
        },
        "FID": fid,
    }
    (output_dir / "publishable_metrics.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")

    figure = save_summary_figure(output_dir, overall, snr_rows)

    report = output_dir / "publication_report.md"
    lf = overall["LF"]
    hf = overall["HF"]
    synthetic = overall["synthetic_HF"]
    lf_hf = overall["LF_vs_HF"]
    syn_hf = overall["synthetic_vs_HF"]

    subject_fid_table = (
        "| Subject | FID HF vs LF | FID HF vs synthetic HF |\n"
        "|---|---:|---:|\n"
        + "".join(
            f"| {row['subject']} | {row['FID_HF_vs_LF']:.4f} | "
            f"{row['FID_HF_vs_synthetic_HF']:.4f} |\n"
            for _, row in fid_subject.iterrows()
        )
    )

    report.write_text(
        "# Publishable Physics-Informed Simulated High-Field Evaluation\n\n"
        "## Dataset and Method\n\n"
        "- 15 volumes: 3 subjects x 5 simulated days\n"
        "- Data: `niv_raw_data/data_sim_check/59228_D43_9/train_test`\n"
        "- Best checkpoint: `residual_srr_unet_l2_ssim_edge_checkpoint.keras`\n"
        "- Predictions were evaluated against normalized simulated high-field reference volumes.\n"
        "- SNR is reported using a fixed foreground threshold of 0.05 on normalized volumes:\n"
        "  `foreground SNR = mean(foreground) / standard_deviation(background)`.\n"
        "- FID was computed from InceptionV3 global-average-pooling features extracted from all axial slices,\n"
        "  resized to 299 x 299 and converted to RGB. Lower FID indicates closer image-distribution similarity.\n\n"
        "## Overall Results\n\n"
        "| Comparison | PSNR (dB) | SSIM | MSE | MAE | RMSE | NCC | FID |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        f"| Simulated LF vs simulated HF | {lf_hf['PSNR']['mean']:.4f} ± {lf_hf['PSNR']['std']:.4f} | "
        f"{lf_hf['SSIM']['mean']:.4f} ± {lf_hf['SSIM']['std']:.4f} | "
        f"{lf_hf['MSE']['mean']:.6f} ± {lf_hf['MSE']['std']:.6f} | "
        f"{lf_hf['MAE']['mean']:.6f} ± {lf_hf['MAE']['std']:.6f} | "
        f"{lf_hf['RMSE']['mean']:.6f} ± {lf_hf['RMSE']['std']:.6f} | "
        f"{lf_hf['NCC']['mean']:.4f} ± {lf_hf['NCC']['std']:.4f} | "
        f"{fid['FID_HF_vs_LF']:.4f} |\n"
        f"| Synthetic HF vs simulated HF | {syn_hf['PSNR']['mean']:.4f} ± {syn_hf['PSNR']['std']:.4f} | "
        f"{syn_hf['SSIM']['mean']:.4f} ± {syn_hf['SSIM']['std']:.4f} | "
        f"{syn_hf['MSE']['mean']:.6f} ± {syn_hf['MSE']['std']:.6f} | "
        f"{syn_hf['MAE']['mean']:.6f} ± {syn_hf['MAE']['std']:.6f} | "
        f"{syn_hf['RMSE']['mean']:.6f} ± {syn_hf['RMSE']['std']:.6f} | "
        f"{syn_hf['NCC']['mean']:.4f} ± {syn_hf['NCC']['std']:.4f} | "
        f"{fid['FID_HF_vs_synthetic_HF']:.4f} |\n\n"
        "## Image SNR\n\n"
        "| Image type | Global SNR (dB) | Foreground SNR (dB) |\n"
        "|---|---:|---:|\n"
        f"| Simulated LF | {lf['SNR_global_dB']['mean']:.4f} ± {lf['SNR_global_dB']['std']:.4f} | "
        f"{lf['SNR_foreground_dB']['mean']:.4f} ± {lf['SNR_foreground_dB']['std']:.4f} |\n"
        f"| Synthetic HF | {synthetic['SNR_global_dB']['mean']:.4f} ± {synthetic['SNR_global_dB']['std']:.4f} | "
        f"{synthetic['SNR_foreground_dB']['mean']:.4f} ± {synthetic['SNR_foreground_dB']['std']:.4f} |\n"
        f"| Simulated HF reference | {hf['SNR_global_dB']['mean']:.4f} ± {hf['SNR_global_dB']['std']:.4f} | "
        f"{hf['SNR_foreground_dB']['mean']:.4f} ± {hf['SNR_foreground_dB']['std']:.4f} |\n\n"
        "## Subject-Level FID\n\n"
        + subject_fid_table
        + "\n\n## Outputs\n\n"
        f"- Summary figure: [{figure.name}]({figure.name})\n"
        "- Per-volume metrics: `evaluation_metrics.csv`\n"
        "- Per-volume SNR: `snr_metrics.csv`\n"
        "- Subject FID: `fid_subject_metrics.csv`\n"
        "- Machine-readable metrics: `publishable_metrics.json`\n",
        encoding="utf-8",
    )

    print(f"Report: {report}")
    print(f"Summary figure: {figure}")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
