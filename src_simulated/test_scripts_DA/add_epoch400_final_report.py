"""Aggregate enhanced epoch-400 forward and reverse CycleGAN metrics."""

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
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input


def aggregate(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": float("nan"), "std": 0.0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def volume_to_images(volume):
    volume = np.asarray(volume, dtype=np.float32)
    images = []
    for index in range(volume.shape[0]):
        image = np.clip(volume[index], -1.0, 1.0)
        image = ((image + 1.0) * 127.5).astype(np.float32)
        images.append(np.repeat(image[..., np.newaxis], 3, axis=-1))
    images = np.stack(images, axis=0)
    images = tf.image.resize(images, (299, 299)).numpy().astype(np.float32)
    return preprocess_input(images)


def extract_features(volumes, model):
    images = np.concatenate([volume_to_images(volume) for volume in volumes], axis=0)
    return model.predict(images, batch_size=32, verbose=0)


def frechet(real_features, fake_features):
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)
    covariance = sqrtm(sigma_real.dot(sigma_fake))
    if np.iscomplexobj(covariance):
        covariance = covariance.real
    return float(np.real(
        np.square(mu_real - mu_fake).sum()
        + np.trace(sigma_real + sigma_fake - 2.0 * covariance)
    ))


def load_category(root, category, frame):
    result = {}
    for subject, subject_frame in frame.groupby("subject_id"):
        real = []
        fake = []
        for _, row in subject_frame.iterrows():
            hf_name = row["file"]
            real_dir = root / category
            if category == "hf":
                real_dir = root / "hf"
            elif category == "synth_hf":
                real_dir = root / "synthetic_hf"
            elif category == "synth_lf":
                real_dir = root / "synthetic_lf"
            elif category == "recon_lf":
                real_dir = root / "reconstructed_lf"
            elif category == "recon_hf":
                real_dir = root / "reconstructed_hf"
            real.append(nib.load(real_dir / str(subject) / hf_name).get_fdata(dtype=np.float32))
        result[str(subject)] = real
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="niv_results/evaluate_prospective_synthNiV_hf/epoch_400_final",
    )
    args = parser.parse_args()
    root = Path(args.root)
    frame = pd.read_csv(root / "metrics_roundtrip_all_visits.csv")

    comparisons = {
        "HF_vs_synthetic_HF": {
            "PSNR": "PSNR_hf_vs_synth_hf",
            "SSIM": "SSIM_hf_vs_synth_hf",
            "MSE": "MSE_hf_vs_synth_hf",
            "MAE": "MAE_hf_vs_synth_hf",
            "RMSE": "RMSE_hf_vs_synth_hf",
            "NCC": "NCC_hf_vs_synth_hf",
        },
        "HF_vs_synthetic_LF": {
            "PSNR": "PSNR_hf_vs_synth_lf",
            "SSIM": "SSIM_hf_vs_synth_lf",
            "MSE": "MSE_hf_vs_synth_lf",
            "MAE": "MAE_hf_vs_synth_lf",
            "RMSE": "RMSE_hf_vs_synth_lf",
            "NCC": "NCC_hf_vs_synth_lf",
        },
        "synthetic_LF_vs_reconstructed_LF": {
            "PSNR": "PSNR_synth_lf_vs_recon_lf",
            "SSIM": "SSIM_synth_lf_vs_recon_lf",
            "MSE": "MSE_synth_lf_vs_recon_lf",
            "MAE": "MAE_synth_lf_vs_recon_lf",
            "RMSE": "RMSE_synth_lf_vs_recon_lf",
            "NCC": "NCC_synth_lf_vs_recon_lf",
        },
    }

    overall = {}
    for comparison, metrics in comparisons.items():
        overall[comparison] = {
            metric: aggregate(frame[column])
            for metric, column in metrics.items()
        }

    subject_rows = []
    for subject, subject_frame in frame.groupby("subject_id"):
        row = {"subject": str(subject), "evaluated": len(subject_frame)}
        for comparison, metrics in comparisons.items():
            for metric, column in metrics.items():
                values = aggregate(subject_frame[column])
                row[f"{comparison}_{metric}_mean"] = values["mean"]
                row[f"{comparison}_{metric}_std"] = values["std"]
        subject_rows.append(row)
    subject_metrics = pd.DataFrame(subject_rows)
    subject_metrics.to_csv(root / "metrics_subject_mean_sd.csv", index=False)

    inception = InceptionV3(include_top=False, pooling="avg", input_shape=(299, 299, 3))

    categories = {
        "hf": load_category(root, "hf", frame),
        "synthetic_hf": load_category(root, "synthetic_hf", frame),
        "synthetic_lf": load_category(root, "synthetic_lf", frame),
        "reconstructed_lf": load_category(root, "reconstructed_lf", frame),
    }

    fid_rows = []
    fid_overall = {}
    fid_pairs = [
        ("HF_vs_synthetic_HF", "hf", "synthetic_hf"),
        ("HF_vs_synthetic_LF", "hf", "synthetic_lf"),
        ("synthetic_LF_vs_reconstructed_LF", "synthetic_lf", "reconstructed_lf"),
    ]
    for subject in sorted(categories["hf"]):
        row = {"subject": subject}
        for name, real_category, fake_category in fid_pairs:
            row[f"FID_{name}"] = frechet(
                extract_features(categories[real_category][subject], inception),
                extract_features(categories[fake_category][subject], inception),
            )
        fid_rows.append(row)
    fid_subject = pd.DataFrame(fid_rows)
    fid_subject.to_csv(root / "metrics_subject_fid_final.csv", index=False)

    for name, real_category, fake_category in fid_pairs:
        real = [volume for subject in sorted(categories[real_category]) for volume in categories[real_category][subject]]
        fake = [volume for subject in sorted(categories[fake_category]) for volume in categories[fake_category][subject]]
        fid_overall[name] = frechet(
            extract_features(real, inception),
            extract_features(fake, inception),
        )

    output = {
        "checkpoint_epoch": 400,
        "total_visits": len(frame),
        "subjects": sorted(frame["subject_id"].astype(str).unique().tolist()),
        "overall": overall,
        "FID": fid_overall,
        "subject_FID": fid_subject.to_dict("records"),
    }
    (root / "publication_metrics_final.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    report = root / "publication_summary_final.md"
    lines = [
        "# CycleGAN Prospective Round-Trip Evaluation (Epoch 400 Final)",
        "",
        "- Subjects: 26184, 59081, 59228",
        "- Visits: 15",
        "- ± values are sample standard deviations across visits.",
        "",
        "## Overall Forward and Reverse Comparisons",
        "",
        "| Comparison | PSNR (dB) +/- SD | SSIM +/- SD | MSE +/- SD | MAE +/- SD | RMSE +/- SD | NCC +/- SD | FID |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("HF_vs_synthetic_HF", "HF_vs_synthetic_LF", "synthetic_LF_vs_reconstructed_LF"):
        metric = overall[name]
        fid_name = name
        lines.append(
            f"| {name.replace('_', ' ')} "
            f"| {metric['PSNR']['mean']:.4f} +/- {metric['PSNR']['std']:.4f} "
            f"| {metric['SSIM']['mean']:.4f} +/- {metric['SSIM']['std']:.4f} "
            f"| {metric['MSE']['mean']:.6f} +/- {metric['MSE']['std']:.6f} "
            f"| {metric['MAE']['mean']:.6f} +/- {metric['MAE']['std']:.6f} "
            f"| {metric['RMSE']['mean']:.6f} +/- {metric['RMSE']['std']:.6f} "
            f"| {metric['NCC']['mean']:.4f} +/- {metric['NCC']['std']:.4f} "
            f"| {fid_overall[fid_name]:.4f} |"
        )

    lines.extend([
        "",
        "## Subject-Level Summary",
        "",
        "| Subject | HF vs synthHF PSNR +/- SD | HF vs synthHF SSIM +/- SD | HF vs synthLF PSNR +/- SD | HF vs synthLF SSIM +/- SD | SynthLF vs reconLF PSNR +/- SD | SynthLF vs reconLF SSIM +/- SD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, row in subject_metrics.iterrows():
        subject = row["subject"]
        subject_fid = fid_subject[fid_subject["subject"] == subject].iloc[0]
        lines.append(
            f"| {subject} "
            f"| {row['HF_vs_synthetic_HF_PSNR_mean']:.4f} +/- {row['HF_vs_synthetic_HF_PSNR_std']:.4f} "
            f"| {row['HF_vs_synthetic_HF_SSIM_mean']:.4f} +/- {row['HF_vs_synthetic_HF_SSIM_std']:.4f} "
            f"| {row['HF_vs_synthetic_LF_PSNR_mean']:.4f} +/- {row['HF_vs_synthetic_LF_PSNR_std']:.4f} "
            f"| {row['HF_vs_synthetic_LF_SSIM_mean']:.4f} +/- {row['HF_vs_synthetic_LF_SSIM_std']:.4f} "
            f"| {row['synthetic_LF_vs_reconstructed_LF_PSNR_mean']:.4f} +/- "
            f"{row['synthetic_LF_vs_reconstructed_LF_PSNR_std']:.4f} "
            f"| {row['synthetic_LF_vs_reconstructed_LF_SSIM_mean']:.4f} +/- "
            f"{row['synthetic_LF_vs_reconstructed_LF_SSIM_std']:.4f} |"
        )

    lines.extend([
        "",
        "## Subject-Level FID",
        "",
        "| Subject | HF vs synthHF | HF vs synthLF | synthLF vs reconLF |",
        "|---|---:|---:|---:|",
    ])
    for _, row in fid_subject.iterrows():
        lines.append(
            f"| {row['subject']} "
            f"| {row['FID_HF_vs_synthetic_HF']:.4f} "
            f"| {row['FID_HF_vs_synthetic_LF']:.4f} "
            f"| {row['FID_synthetic_LF_vs_reconstructed_LF']:.4f} |"
        )

    lines.extend([
        "",
        "## Outputs",
        "",
        "- `metrics_roundtrip_all_visits.csv`",
        "- `metrics_subject_mean_sd.csv`",
        "- `metrics_subject_fid_final.csv`",
        "- `publication_metrics_final.json`",
        "- `hf/`, `synthetic_lf/`, `synthetic_hf/`, `reconstructed_lf/`, `reconstructed_hf/`",
    ])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    names = ["HF vs synthHF", "HF vs synthLF", "SynthLF vs reconLF"]
    psnr = [overall[name]["PSNR"]["mean"] for name in ("HF_vs_synthetic_HF", "HF_vs_synthetic_LF", "synthetic_LF_vs_reconstructed_LF")]
    ssim = [overall[name]["SSIM"]["mean"] for name in ("HF_vs_synthetic_HF", "HF_vs_synthetic_LF", "synthetic_LF_vs_reconstructed_LF")]
    fid = [fid_overall[name] for name in ("HF_vs_synthetic_HF", "HF_vs_synthetic_LF", "synthetic_LF_vs_reconstructed_LF")]
    axes[0].bar(names, psnr, color=["#4d70a8", "#8fb3d9", "#7fcdbb"])
    axes[0].set_ylabel("PSNR (dB)")
    axes[1].bar(names, ssim, color=["#4d70a8", "#8fb3d9", "#7fcdbb"])
    axes[1].set_ylabel("SSIM")
    axes[2].bar(names, fid, color=["#4d70a8", "#8fb3d9", "#7fcdbb"])
    axes[2].set_ylabel("FID")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    figure = root / "publication_summary_final.png"
    fig.savefig(figure, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(output, indent=2))
    print(f"Report: {report}")
    print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
