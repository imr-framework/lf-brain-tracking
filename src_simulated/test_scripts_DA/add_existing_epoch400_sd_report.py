"""Add mean ± SD metrics to an existing epoch-400 constant-parameter result folder."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity


def aggregate(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def pair_metrics(real, fake):
    real = np.asarray(real, dtype=np.float32)
    fake = np.asarray(fake, dtype=np.float32)
    difference = fake - real
    mse = float(mean_squared_error(real, fake))
    data_range = float(np.ptp(real))
    if data_range <= 0:
        data_range = 1.0
    real_flat = real.ravel()
    fake_flat = fake.ravel()
    ncc = (
        float(np.corrcoef(real_flat, fake_flat)[0, 1])
        if np.std(real_flat) > 0 and np.std(fake_flat) > 0
        else 0.0
    )
    return {
        "PSNR": float(peak_signal_noise_ratio(real, fake, data_range=data_range)),
        "SSIM": float(structural_similarity(
            real,
            fake,
            data_range=data_range,
            win_size=7 if min(real.shape) >= 7 else 3,
        )),
        "MSE": mse,
        "MAE": float(np.mean(np.abs(difference))),
        "RMSE": float(np.sqrt(mse)),
        "NCC": ncc,
    }


def main():
    root = Path("niv_results/evaluate_prospective_synthNiV_hf/epoch_400_constant_params")
    frame = pd.read_csv(root / "metrics_roundtrip_all_visits.csv")
    fid_subject = pd.read_csv(root / "metrics_subject_fid.csv")

    rows = []
    for _, source in frame.iterrows():
        subject = str(source["subject_id"])
        name = source["file"]
        hf = nib.load(root / "hf" / subject / name).get_fdata(dtype=np.float32)
        synthetic_hf = nib.load(root / "synthetic_hf" / subject / name).get_fdata(dtype=np.float32)
        synthetic_lf = nib.load(root / "synthetic_lf" / subject / name).get_fdata(dtype=np.float32)

        hf_synth_hf = pair_metrics(hf, synthetic_hf)
        hf_synth_lf = pair_metrics(hf, synthetic_lf)
        row = {"subject": subject, "file": name}
        for metric, value in hf_synth_hf.items():
            row[f"{metric}_HF_vs_synthHF"] = value
        for metric, value in hf_synth_lf.items():
            row[f"{metric}_HF_vs_synthLF"] = value
        rows.append(row)

    detailed = pd.DataFrame(rows)
    detailed.to_csv(root / "metrics_roundtrip_extended.csv", index=False)

    comparisons = {
        "HF_vs_synthHF": "HF_vs_synthHF",
        "HF_vs_synthLF": "HF_vs_synthLF",
    }
    overall = {}
    subject_summary = []
    fid_map = {}
    for _, row in fid_subject.iterrows():
        values = {
            "FID": float(row["fid_hf_vs_synth_hf"]),
            "FID_LF": float(row["fid_hf_vs_synth_lf"]),
        }
        subject_key = str(int(float(row["subject_id"]))).strip()
        fid_map[subject_key] = values
        fid_map[int(row["subject_id"])] = values

    for comparison_name, suffix in comparisons.items():
        overall[comparison_name] = {}
        for metric in ("PSNR", "SSIM", "MSE", "MAE", "RMSE", "NCC"):
            overall[comparison_name][metric] = aggregate(
                detailed[f"{metric}_{suffix}"]
            )

    for subject, group in detailed.groupby("subject"):
        subject = str(subject).strip()
        row = {"subject": subject, "evaluated": len(group)}
        for comparison_name, suffix in comparisons.items():
            for metric in ("PSNR", "SSIM", "MSE", "MAE", "RMSE", "NCC"):
                values = aggregate(group[f"{metric}_{suffix}"])
                row[f"{comparison_name}_{metric}_mean"] = values["mean"]
                row[f"{comparison_name}_{metric}_std"] = values["std"]
        lookup = fid_map.get(subject)
        if lookup is None:
            lookup = fid_map.get(str(int(float(subject))))
        if lookup is None:
            raise KeyError(f"FID not found for subject {subject}")
        row["FID"] = lookup["FID"]
        row["FID_LF"] = lookup["FID_LF"]
        subject_summary.append(row)

    subject_frame = pd.DataFrame(subject_summary)
    subject_frame.to_csv(root / "metrics_subject_mean_sd.csv", index=False)

    overall_json = {
        "subjects": sorted(detailed["subject"].unique().tolist()),
        "total_visits": len(detailed),
        "checkpoint_epoch": 400,
        "overall": overall,
        "FID": {
            "HF_vs_synthHF": float(json.loads(
                (root / "metrics_overall_summary.json").read_text()
            )["overall_fid_hf_vs_synth_hf"]),
            "HF_vs_synthLF": float(json.loads(
                (root / "metrics_overall_summary.json").read_text()
            )["overall_fid_hf_vs_synth_lf"]),
        },
        "subject_FID": fid_map,
    }
    (root / "metrics_overall_mean_sd.json").write_text(
        json.dumps(overall_json, indent=2), encoding="utf-8"
    )

    report = root / "publication_summary_final.md"
    lines = [
        "# CycleGAN Prospective Evaluation (Epoch 400 Constant Parameters)",
        "",
        "- Subjects: 26184, 59081, 59228",
        "- Visits: 15",
        "- ± values are sample standard deviations across visits.",
        "",
        "## Overall Results",
        "",
        "| Comparison | PSNR (dB) +/- SD | SSIM +/- SD | MSE +/- SD | MAE +/- SD | RMSE +/- SD | NCC +/- SD | FID |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fid_overall = overall_json["FID"]
    for comparison, suffix in (
        ("HF_vs_synthHF", "HF_vs_synthHF"),
        ("HF_vs_synthLF", "HF_vs_synthLF"),
    ):
        metric = overall[comparison]
        fid = fid_overall[comparison]
        lines.append(
            f"| {comparison.replace('_', ' ')} "
            f"| {metric['PSNR']['mean']:.4f} +/- {metric['PSNR']['std']:.4f} "
            f"| {metric['SSIM']['mean']:.4f} +/- {metric['SSIM']['std']:.4f} "
            f"| {metric['MSE']['mean']:.6f} +/- {metric['MSE']['std']:.6f} "
            f"| {metric['MAE']['mean']:.6f} +/- {metric['MAE']['std']:.6f} "
            f"| {metric['RMSE']['mean']:.6f} +/- {metric['RMSE']['std']:.6f} "
            f"| {metric['NCC']['mean']:.4f} +/- {metric['NCC']['std']:.4f} "
            f"| {fid:.4f} |"
        )

    lines.extend([
        "",
        "## Subject-Level Results",
        "",
        "| Subject | HF vs synthHF PSNR +/- SD | SSIM +/- SD | MSE +/- SD | FID | HF vs synthLF PSNR +/- SD | SSIM +/- SD | MSE +/- SD | FID |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, row in subject_frame.iterrows():
        subject = row["subject"]
        lines.append(
            f"| {subject} "
            f"| {row['HF_vs_synthHF_PSNR_mean']:.4f} +/- {row['HF_vs_synthHF_PSNR_std']:.4f} "
            f"| {row['HF_vs_synthHF_SSIM_mean']:.4f} +/- {row['HF_vs_synthHF_SSIM_std']:.4f} "
            f"| {row['HF_vs_synthHF_MSE_mean']:.6f} +/- {row['HF_vs_synthHF_MSE_std']:.6f} "
            f"| {row['FID']:.4f} "
            f"| {row['HF_vs_synthLF_PSNR_mean']:.4f} +/- {row['HF_vs_synthLF_PSNR_std']:.4f} "
            f"| {row['HF_vs_synthLF_SSIM_mean']:.4f} +/- {row['HF_vs_synthLF_SSIM_std']:.4f} "
            f"| {row['HF_vs_synthLF_MSE_mean']:.6f} +/- {row['HF_vs_synthLF_MSE_std']:.6f} "
            f"| {row['FID_LF']:.4f} |"
        )

    lines.extend([
        "",
        "## Files",
        "",
        "- `metrics_roundtrip_all_visits.csv`",
        "- `metrics_roundtrip_extended.csv`",
        "- `metrics_subject_mean_sd.csv`",
        "- `metrics_overall_mean_sd.json`",
        "- `metrics_subject_fid.csv`",
    ])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(overall_json, indent=2))
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
