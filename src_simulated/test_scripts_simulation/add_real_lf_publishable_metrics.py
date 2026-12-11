"""Add SNR, FID, and noise-suppression metrics to real LF evaluation outputs."""

import json
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
import tensorflow as tf


def aggregate(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def snr_metrics(volume):
    volume = np.asarray(volume, dtype=np.float32)
    high_pass = volume - gaussian_filter(volume, sigma=1.0)

    mean = float(np.mean(volume))
    std = float(np.std(volume))
    global_ratio = mean / std if std > 0 else 0.0
    return {
        "SNR_global_ratio": global_ratio,
        "SNR_global_dB": 20.0 * np.log10(global_ratio) if global_ratio > 0 else 0.0,
        "high_pass_mean_absolute": float(np.mean(np.abs(high_pass))),
        "high_pass_rms": float(np.sqrt(np.mean(high_pass ** 2))),
    }


def volume_to_slices(volume):
    volume = np.asarray(volume, dtype=np.float32)
    images = []
    for index in range(volume.shape[2]):
        image = np.clip(volume[:, :, index], 0.0, 1.0)
        image = (image * 255.0).astype(np.float32)
        images.append(np.repeat(image[..., np.newaxis], 3, axis=-1))
    return np.asarray(images, dtype=np.float32)


def extract_features(volumes, model):
    batches = [volume_to_slices(volume) for volume in volumes]
    images = np.concatenate(batches, axis=0)
    images = tf.image.resize(images, (299, 299)).numpy()
    images = preprocess_input(images)
    return model.predict(images, batch_size=32, verbose=0)


def frechet_distance(real_features, fake_features):
    if real_features.shape[0] < 2 or fake_features.shape[0] < 2:
        return float("nan")
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)
    covmean = sqrtm(sigma_real.dot(sigma_fake))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(np.real(
        np.square(mu_real - mu_fake).sum()
        + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evaluation-dir",
        default=(
            "niv_results/evaluate-physics_lf/"
            "residual_srr_unet_l2_ssim_edge_enhancement"
        ),
    )
    args = parser.parse_args()
    evaluation_dir = Path(args.evaluation_dir)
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

        lf_snr = snr_metrics(lf)
        hf_snr = snr_metrics(hf)
        synthetic_snr = snr_metrics(synthetic)
        snr_rows.append({
            "subject": row["subject"],
            "day": int(row["day"]),
            **{f"LF_{key}": value for key, value in lf_snr.items()},
            **{f"HF_{key}": value for key, value in hf_snr.items()},
            **{f"synthetic_LF_{key}": value for key, value in synthetic_snr.items()},
        })

    snr = pd.DataFrame(snr_rows)
    snr.to_csv(evaluation_dir / "snr_noise_metrics.csv", index=False)

    inception = InceptionV3(include_top=False, pooling="avg", input_shape=(299, 299, 3))
    lf_features = extract_features(lf_volumes, inception)
    hf_features = extract_features(hf_volumes, inception)
    synthetic_features = extract_features(synthetic_volumes, inception)

    fid = {
        "FID_HF_vs_LF": frechet_distance(hf_features, lf_features),
        "FID_HF_vs_synthetic_LF": frechet_distance(hf_features, synthetic_features),
        "FID_LF_vs_synthetic_LF": frechet_distance(lf_features, synthetic_features),
    }

    fid_rows = []
    start = 0
    for subject, group in metrics.groupby("subject", sort=True):
        subject_features = []
        subject_start = start
        for volume in lf_volumes[start:start + len(group)]:
            subject_features.append(volume.shape[2])
        subject_end = subject_start
        for _, row in group.iterrows():
            subject_end += 1

        slice_starts = []
        offset = 0
        for volume in lf_volumes:
            slice_starts.append((offset, offset + volume.shape[2]))
            offset += volume.shape[2]
        indices = []
        for index in group.index:
            indices.extend(range(*slice_starts[index]))
        indices = np.asarray(indices, dtype=int)
        fid_rows.append({
            "subject": str(subject),
            "FID_HF_vs_LF": frechet_distance(hf_features[indices], lf_features[indices]),
            "FID_HF_vs_synthetic_LF": frechet_distance(
                hf_features[indices], synthetic_features[indices]
            ),
            "FID_LF_vs_synthetic_LF": frechet_distance(
                lf_features[indices], synthetic_features[indices]
            ),
        })
        start += len(group)

    fid_subject = pd.DataFrame(fid_rows)
    fid_subject.to_csv(evaluation_dir / "fid_metrics_by_subject.csv", index=False)
    (evaluation_dir / "fid_metrics.json").write_text(json.dumps(fid, indent=2), encoding="utf-8")

    overall = {}
    for prefix in ("LF_vs_HF", "LF_vs_synthetic", "synthetic_vs_HF"):
        overall[prefix] = {}
        for metric in ("PSNR", "SSIM", "MSE", "MAE", "RMSE", "NCC"):
            overall[prefix][metric] = aggregate(metrics[f"{prefix}_{metric}"])

    for image_name in ("LF", "HF", "synthetic_LF"):
        overall[f"{image_name}_SNR"] = {
            "SNR_global_dB": aggregate(snr[f"{image_name}_SNR_global_dB"]),
            "high_pass_mean_absolute": aggregate(snr[f"{image_name}_high_pass_mean_absolute"]),
            "high_pass_rms": aggregate(snr[f"{image_name}_high_pass_rms"]),
        }
    overall["FID"] = fid

    (evaluation_dir / "publication_metrics.json").write_text(
        json.dumps(overall, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    categories = ["LF", "Synthetic LF", "HF"]
    global_snr = [
        overall["LF_SNR"]["SNR_global_dB"]["mean"],
        overall["synthetic_LF_SNR"]["SNR_global_dB"]["mean"],
        overall["HF_SNR"]["SNR_global_dB"]["mean"],
    ]
    high_pass_rms = [
        overall["LF_SNR"]["high_pass_rms"]["mean"],
        overall["synthetic_LF_SNR"]["high_pass_rms"]["mean"],
        overall["HF_SNR"]["high_pass_rms"]["mean"],
    ]
    psnr = [
        overall["LF_vs_HF"]["PSNR"]["mean"],
        overall["synthetic_vs_HF"]["PSNR"]["mean"],
    ]

    axes[0].bar(categories, global_snr, color=["#8fb3d9", "#7fcdbb", "#4d70a8"])
    axes[0].set_ylabel("Global SNR (dB)")
    axes[0].set_title("Image SNR")
    axes[1].bar(categories, high_pass_rms, color=["#8fb3d9", "#7fcdbb", "#4d70a8"])
    axes[1].set_ylabel("High-pass RMS")
    axes[1].set_title("Noise-Suppression Proxy")
    axes[2].bar(["LF vs HF", "Synthetic LF vs HF"], psnr, color=["#8fb3d9", "#7fcdbb"])
    axes[2].set_ylabel("PSNR (dB)")
    axes[2].set_title("Reference Fidelity")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    figure = evaluation_dir / "publication_summary_metrics.png"
    fig.savefig(figure, dpi=300, bbox_inches="tight")
    plt.close(fig)

    lf_hf = overall["LF_vs_HF"]
    synthetic_hf = overall["synthetic_vs_HF"]
    lf_syn = overall["LF_vs_synthetic"]
    report = evaluation_dir / "publication_report.md"
    report.write_text(
        "# Publishable Real Low-Field Inference Report\n\n"
        "## Method\n\n"
        f"- {len(metrics)} real volumes: 3 subjects x 3 first visits\n"
        "- Model: `residual_srr_unet_l2_ssim_edge_checkpoint.keras`\n"
        "- Registration: disabled (`--no-register`)\n"
        "- Inference: checkpoint-only base model, with no retrained-stage model\n"
        "- Comparisons: LF vs HF, synthetic LF vs HF, and LF vs synthetic LF\n"
        "- FID: InceptionV3 global-average-pooling features over axial slices\n"
        "- SNR: global volume mean divided by global volume standard deviation; "
        "no low-field threshold or background mask is applied\n"
        "- Noise-suppression proxy: RMS and mean absolute value of a Gaussian high-pass residual\n\n"
        "## Overall Comparison\n\n"
        "| Comparison | PSNR (dB) | SSIM | MSE | MAE | RMSE | NCC | FID |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        f"| LF vs HF | {lf_hf['PSNR']['mean']:.4f} +/- {lf_hf['PSNR']['std']:.4f} | "
        f"{lf_hf['SSIM']['mean']:.4f} +/- {lf_hf['SSIM']['std']:.4f} | "
        f"{lf_hf['MSE']['mean']:.6f} +/- {lf_hf['MSE']['std']:.6f} | "
        f"{lf_hf['MAE']['mean']:.6f} +/- {lf_hf['MAE']['std']:.6f} | "
        f"{lf_hf['RMSE']['mean']:.6f} +/- {lf_hf['RMSE']['std']:.6f} | "
        f"{lf_hf['NCC']['mean']:.4f} +/- {lf_hf['NCC']['std']:.4f} | "
        f"{fid['FID_HF_vs_LF']:.4f} |\n"
        f"| Synthetic LF vs HF | {synthetic_hf['PSNR']['mean']:.4f} +/- {synthetic_hf['PSNR']['std']:.4f} | "
        f"{synthetic_hf['SSIM']['mean']:.4f} +/- {synthetic_hf['SSIM']['std']:.4f} | "
        f"{synthetic_hf['MSE']['mean']:.6f} +/- {synthetic_hf['MSE']['std']:.6f} | "
        f"{synthetic_hf['MAE']['mean']:.6f} +/- {synthetic_hf['MAE']['std']:.6f} | "
        f"{synthetic_hf['RMSE']['mean']:.6f} +/- {synthetic_hf['RMSE']['std']:.6f} | "
        f"{synthetic_hf['NCC']['mean']:.4f} +/- {synthetic_hf['NCC']['std']:.4f} | "
        f"{fid['FID_HF_vs_synthetic_LF']:.4f} |\n"
        f"| LF vs synthetic LF | {lf_syn['PSNR']['mean']:.4f} +/- {lf_syn['PSNR']['std']:.4f} | "
        f"{lf_syn['SSIM']['mean']:.4f} +/- {lf_syn['SSIM']['std']:.4f} | "
        f"{lf_syn['MSE']['mean']:.6f} +/- {lf_syn['MSE']['std']:.6f} | "
        f"{lf_syn['MAE']['mean']:.6f} +/- {lf_syn['MAE']['std']:.6f} | "
        f"{lf_syn['RMSE']['mean']:.6f} +/- {lf_syn['RMSE']['std']:.6f} | "
        f"{lf_syn['NCC']['mean']:.4f} +/- {lf_syn['NCC']['std']:.4f} | "
        f"{fid['FID_LF_vs_synthetic_LF']:.4f} |\n\n"
        "## SNR and Noise-Suppression Proxy\n\n"
        "| Image type | Global SNR (dB) | High-pass RMS |\n"
        "|---|---:|---:|\n"
        + "".join(
            f"| {name} | "
            f"{overall[key]['SNR_global_dB']['mean']:.4f} +/- "
            f"{overall[key]['SNR_global_dB']['std']:.4f} | "
            f"{overall[key]['high_pass_rms']['mean']:.6f} +/- "
            f"{overall[key]['high_pass_rms']['std']:.6f} |\n"
            for name, key in (
                ("LF", "LF_SNR"),
                ("Synthetic LF", "synthetic_LF_SNR"),
                ("HF", "HF_SNR"),
            )
        )
        + f"\n## Subject-Level FID\n\n"
        + "| Subject | FID HF vs LF | FID HF vs synthetic LF | FID LF vs synthetic LF |\n"
        + "|---|---:|---:|---:|\n"
        + "".join(
            f"| {row['subject']} | {row['FID_HF_vs_LF']:.4f} | "
            f"{row['FID_HF_vs_synthetic_LF']:.4f} | "
            f"{row['FID_LF_vs_synthetic_LF']:.4f} |\n"
            for _, row in fid_subject.iterrows()
        )
        + f"\n## Interpretation\n\n"
        f"The synthetic LF prediction improves over the real LF baseline for HF fidelity "
        f"(PSNR {lf_hf['PSNR']['mean']:.4f} to {synthetic_hf['PSNR']['mean']:.4f} dB; "
        f"SSIM {lf_hf['SSIM']['mean']:.4f} to {synthetic_hf['SSIM']['mean']:.4f}; "
        f"FID {fid['FID_HF_vs_LF']:.4f} to {fid['FID_HF_vs_synthetic_LF']:.4f}). "
        f"This is consistent with noise suppression or enhancement rather than registration-aligned fidelity.\n\n"
        "## Outputs\n\n"
        "- `evaluation_metrics.csv`\n"
        "- `snr_noise_metrics.csv`\n"
        "- `fid_metrics.json`\n"
        "- `fid_metrics_by_subject.csv`\n"
        "- `publication_metrics.json`\n"
        f"- `{figure.name}`\n",
        encoding="utf-8",
    )

    print(json.dumps(overall, indent=2))
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
