#!/usr/bin/env python3
"""
Compute reference-based and no-reference image-quality measures for NIfTI volumes.

Examples:
  python compute_psnr_ssim.py reference/ predicted/ --output metrics.csv
  python compute_psnr_ssim.py scan/ --output metrics.csv
  python compute_psnr_ssim.py reference/ predicted/ --fid-mode inception --output metrics
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.linalg import sqrtm
from skimage import filters, metrics
from skimage.measure import shannon_entropy


NIFTI_SUFFIXES = (".nii", ".nii.gz")


def nifti_files(folder: Path) -> Dict[str, Path]:
    files: Dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name.lower().endswith(NIFTI_SUFFIXES):
            relative = path.relative_to(folder).as_posix()
            files[relative] = path
    return files


def load_volume(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32), dtype=np.float32)


def finite_volume(volume: np.ndarray) -> np.ndarray:
    result = np.nan_to_num(volume, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    return result.astype(np.float32, copy=False)


def safe_float(value: float) -> Optional[float]:
    return float(value) if np.isfinite(value) else None


def normalized_mi(reference: np.ndarray, candidate: np.ndarray, bins: int = 64) -> float:
    ref = reference.ravel()
    cand = candidate.ravel()
    ref_bins = np.linspace(ref.min(), ref.max() + np.finfo(np.float32).eps, bins + 1)
    cand_bins = np.linspace(cand.min(), cand.max() + np.finfo(np.float32).eps, bins + 1)
    ref_hist = np.histogram(ref, ref_bins)[0]
    cand_hist = np.histogram(cand, cand_bins)[0]
    joint_hist = np.histogram2d(ref, cand, bins=(ref_bins, cand_bins))[0]

    ref_prob = ref_hist / max(ref_hist.sum(), 1)
    cand_prob = cand_hist / max(cand_hist.sum(), 1)
    joint_prob = joint_hist / max(joint_hist.sum(), 1)

    ref_nonzero = ref_prob > 0
    cand_nonzero = cand_prob > 0
    joint_nonzero = joint_prob > 0
    h_ref = -np.sum(ref_prob[ref_nonzero] * np.log(ref_prob[ref_nonzero] + 1e-12))
    h_cand = -np.sum(cand_prob[cand_nonzero] * np.log(cand_prob[cand_nonzero] + 1e-12))
    h_joint = -np.sum(joint_prob[joint_nonzero] * np.log(joint_prob[joint_nonzero] + 1e-12))
    if h_ref + h_cand <= 0:
        return 0.0
    mi = h_ref + h_cand - h_joint
    return float(2.0 * mi / (h_ref + h_cand))


def reference_metrics(reference: np.ndarray, candidate: np.ndarray) -> Dict[str, Optional[float]]:
    reference = finite_volume(reference)
    candidate = finite_volume(candidate)
    if reference.shape != candidate.shape:
        raise ValueError(
            f"shape mismatch: reference {reference.shape}, candidate {candidate.shape}"
        )

    difference = candidate - reference
    mse = float(np.mean(difference ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(difference)))
    max_error = float(np.max(np.abs(difference)))
    data_range = float(np.ptp(reference))
    if mse == 0:
        psnr = 100.0
        psnr_reference_range = 100.0
    else:
        psnr = metrics.peak_signal_noise_ratio(reference, candidate, data_range=data_range)
        psnr_reference_range = metrics.peak_signal_noise_ratio(
            reference, candidate,
            data_range=float(max(reference.max(), 1e-8) - min(reference.min(), 0.0)),
        )

    denominator = float(np.sum(reference ** 2))
    nmse = mse / (denominator / reference.size) if denominator > 0 else (0.0 if mse == 0 else None)
    nrmse = rmse / (data_range if data_range > 0 else float(np.max(np.abs(reference))))
    if nrmse is not None:
        nrmse = float(nrmse)

    ref_flat = reference.ravel()
    cand_flat = candidate.ravel()
    ref_centered = ref_flat - np.mean(ref_flat)
    cand_centered = cand_flat - np.mean(cand_flat)
    covariance = float(np.dot(ref_centered, cand_centered) / max(ref_flat.size - 1, 1))
    denominator_ncc = float(np.linalg.norm(ref_centered) * np.linalg.norm(cand_centered))
    ncc = covariance / (denominator_ncc / max(ref_flat.size - 1, 1)) if denominator_ncc > 0 else 0.0
    pearson = float(np.corrcoef(ref_flat, cand_flat)[0, 1]) if np.std(ref_flat) > 0 and np.std(cand_flat) > 0 else 0.0

    ssim = metrics.structural_similarity(
        reference,
        candidate,
        data_range=data_range if data_range > 0 else 1.0,
        channel_axis=None,
        win_size=7 if min(reference.shape) >= 7 else 3,
    )

    ref_mean = float(np.mean(reference))
    cand_mean = float(np.mean(candidate))
    ref_var = float(np.var(reference))
    cand_var = float(np.var(candidate))
    uqi_denominator = (ref_var + cand_var) * (ref_mean ** 2 + cand_mean ** 2)
    uqi = float(4.0 * covariance * ref_mean * cand_mean / uqi_denominator) if uqi_denominator > 0 else 0.0

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_absolute_error": max_error,
        "psnr_db": safe_float(psnr),
        "psnr_full_volume_range_db": safe_float(psnr_reference_range),
        "nrmse": safe_float(nrmse),
        "nmse": safe_float(nmse) if nmse is not None else None,
        "ssim": safe_float(ssim),
        "ncc": safe_float(ncc),
        "pearson_r": safe_float(pearson),
        "universal_quality_index": safe_float(uqi),
        "normalized_mutual_information": safe_float(normalized_mi(reference, candidate)),
    }


def no_reference_metrics(volume: np.ndarray) -> Dict[str, Optional[float]]:
    volume = finite_volume(volume)
    values = volume.ravel()
    mean = float(np.mean(volume))
    std = float(np.std(volume))
    p1, p99 = np.percentile(volume, [1, 99])
    gradient_magnitude = np.sqrt(
        sum(np.asarray(ndimage.sobel(volume, axis=axis), dtype=np.float32) ** 2 for axis in range(volume.ndim))
    )
    laplacian = np.asarray(ndimage.laplace(volume), dtype=np.float32)
    snr = mean / std if std > 0 else None
    cv = std / abs(mean) if abs(mean) > 1e-12 else None

    try:
        otsu_threshold = float(filters.threshold_otsu(volume))
        foreground = volume[volume >= otsu_threshold]
        background = volume[volume < otsu_threshold]
        cnr = (
            abs(float(np.mean(foreground)) - float(np.mean(background))) / (float(np.std(background)) + 1e-12)
            if foreground.size and background.size else None
        )
    except ValueError:
        otsu_threshold = mean
        cnr = None

    histogram = np.histogram(volume, bins=256)[0].astype(np.float64)
    histogram = histogram[histogram > 0]
    histogram = histogram / histogram.sum()
    entropy = float(-np.sum(histogram * np.log2(histogram)))
    adjacent_difference = np.diff(volume, axis=0)
    noise_sigma_mad = float(1.4826 * np.median(np.abs(adjacent_difference - np.median(adjacent_difference)))) if adjacent_difference.size else 0.0

    return {
        "mean": mean,
        "std": std,
        "cv": safe_float(cv),
        "snr": safe_float(snr),
        "entropy": entropy,
        "p1": safe_float(float(p1)),
        "p99": safe_float(float(p99)),
        "laplacian_variance": safe_float(float(np.var(laplacian))),
        "gradient_mean": safe_float(float(np.mean(gradient_magnitude))),
        "gradient_std": safe_float(float(np.std(gradient_magnitude))),
        "otsu_threshold": otsu_threshold,
        "contrast_to_noise_ratio": safe_float(cnr),
        "noise_sigma_mad": noise_sigma_mad,
        "voxel_count": int(values.size),
    }


def resize_for_dataset_features(volume: np.ndarray, size: Tuple[int, int, int] = (64, 64, 32)) -> np.ndarray:
    volume = finite_volume(volume)
    zoom = tuple(float(target) / source for target, source in zip(size, volume.shape))
    return ndimage.zoom(volume, zoom, order=1).astype(np.float32, copy=False)


def statistical_features(folder: Path, max_files: Optional[int]) -> np.ndarray:
    paths = list(nifti_files(folder).values())
    if max_files:
        paths = paths[:max_files]
    features = []
    for path in paths:
        volume = resize_for_dataset_features(load_volume(path))
        volume = (volume - np.mean(volume)) / (np.std(volume) + 1e-8)
        gradient = np.asarray(ndimage.sobel(volume), dtype=np.float32)
        slices = [
            np.mean(volume),
            np.std(volume),
            shannon_entropy(np.histogram(volume, bins=64)[0]),
            float(np.mean(np.abs(gradient))),
            float(np.var(ndimage.laplace(volume))),
        ]
        hist = np.histogram(volume, bins=64, range=(-3.0, 3.0), density=True)[0]
        features.append(np.concatenate((slices, hist)))
    if not features:
        raise ValueError(f"No NIfTI files found in {folder}")
    return np.vstack(features)


def covariance_and_mean(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(features, axis=0)
    covariance = np.cov(features, rowvar=False)
    if covariance.ndim == 0:
        covariance = np.array([[float(covariance)]])
    return covariance, mean


def frechet_distance(real_features: np.ndarray, generated_features: np.ndarray) -> float:
    cov_real, mean_real = covariance_and_mean(real_features)
    cov_generated, mean_generated = covariance_and_mean(generated_features)
    mean_difference = np.sum((mean_real - mean_generated) ** 2)
    covariance_product = cov_real.dot(cov_generated)
    covariance_sqrt = sqrtm(covariance_product.astype(np.complex128))
    if np.iscomplexobj(covariance_sqrt):
        covariance_sqrt = covariance_sqrt.real
    return float(mean_difference + np.trace(cov_real + cov_generated - 2.0 * covariance_sqrt))


def polynomial_mmd(real_features: np.ndarray, generated_features: np.ndarray, degree: int = 3) -> float:
    def gram(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dot = x.dot(y.T)
        return (dot / max(x.shape[1], 1) + 1.0) ** degree

    xx = np.mean(gram(real_features, real_features))
    yy = np.mean(gram(generated_features, generated_features))
    xy = np.mean(gram(real_features, generated_features))
    return float(xx + yy - 2.0 * xy)


def inception_features(folder: Path, max_files: Optional[int], batch_size: int = 16) -> np.ndarray:
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
        from tensorflow.image import resize
    except Exception as exc:
        raise RuntimeError(
            "Inception FID mode requires TensorFlow and Keras. "
            "Use --fid-mode statistical instead."
        ) from exc

    model = InceptionV3(include_top=False, pooling="avg", weights="imagenet")
    paths = list(nifti_files(folder).values())
    if max_files:
        paths = paths[:max_files]
    if not paths:
        raise ValueError(f"No NIfTI files found in {folder}")

    batches: List[np.ndarray] = []
    for path in paths:
        volume = finite_volume(load_volume(path))
        volume = (volume - np.min(volume)) / (np.ptp(volume) + 1e-8)
        indices = np.linspace(0, volume.shape[2] - 1, num=min(16, volume.shape[2]), dtype=int)
        slices = [volume[:, :, int(index)] for index in indices]
        slice_batch = np.stack(
            [np.repeat(np.expand_dims(slice_2d, -1), 3, axis=-1) for slice_2d in slices],
            axis=0,
        )
        rgb = resize(slice_batch, (299, 299), preserve_aspect_ratio=False).numpy()
        batches.append(preprocess_input(rgb * 255.0).astype(np.float32))

    all_features = []
    flat = np.concatenate(batches, axis=0)
    for start in range(0, flat.shape[0], batch_size):
        all_features.append(model.predict(flat[start:start + batch_size], verbose=0))
    return np.vstack(all_features)


def summarize(rows: Sequence[Dict[str, object]], metric_names: Iterable[str]) -> Dict[str, Dict[str, Optional[float]]]:
    summary: Dict[str, Dict[str, Optional[float]]] = {}
    for name in metric_names:
        values = [float(row[name]) for row in rows if row.get(name) is not None and np.isfinite(float(row[name]))]
        summary[name] = {
            "mean": safe_float(float(np.mean(values))) if values else None,
            "std": safe_float(float(np.std(values))) if values else None,
            "median": safe_float(float(np.median(values))) if values else None,
            "min": safe_float(float(np.min(values))) if values else None,
            "max": safe_float(float(np.max(values))) if values else None,
            "count": len(values),
        }
    return summary


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = list(rows[0].keys()) if rows else ["note"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute publication-quality NIfTI image metrics."
    )
    parser.add_argument("folder", type=Path, help="NIfTI folder, or reference folder when using paired mode")
    parser.add_argument("candidate_folder", nargs="?", type=Path, help="Candidate/generated folder for paired mode")
    parser.add_argument("--output", "-o", type=Path, default=Path("nifti_metrics"), help="Output CSV or base path")
    parser.add_argument("--fid-mode", choices=("statistical", "inception"), default="statistical")
    parser.add_argument("--max-files", type=int, default=None, help="Limit dataset-level FID/KID feature extraction")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.folder.is_dir():
        raise SystemExit(f"Folder not found: {args.folder}")
    if args.candidate_folder is not None and not args.candidate_folder.is_dir():
        raise SystemExit(f"Candidate folder not found: {args.candidate_folder}")

    output = args.output
    if output.suffix.lower() == ".csv":
        csv_path = output
        json_path = output.with_suffix(".json")
    else:
        csv_path = output.with_suffix(".csv")
        json_path = output.with_suffix(".json")

    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, str]] = []

    if args.candidate_folder is None:
        for relative, path in nifti_files(args.folder).items():
            try:
                metrics_row: Dict[str, object] = {"filename": relative}
                metrics_row.update(no_reference_metrics(load_volume(path)))
                rows.append(metrics_row)
            except Exception as exc:
                failures.append({"filename": relative, "error": str(exc)})
    else:
        reference_files = nifti_files(args.folder)
        candidate_files = nifti_files(args.candidate_folder)
        for relative in sorted(set(reference_files) & set(candidate_files)):
            try:
                metrics_row: Dict[str, object] = {"filename": relative}
                metrics_row.update(reference_metrics(load_volume(reference_files[relative]), load_volume(candidate_files[relative])))
                metrics_row.update(no_reference_metrics(load_volume(candidate_files[relative])))
                rows.append(metrics_row)
            except Exception as exc:
                failures.append({"filename": relative, "error": str(exc)})

        missing_reference = sorted(set(candidate_files) - set(reference_files))
        missing_candidate = sorted(set(reference_files) - set(candidate_files))
        for relative in missing_reference:
            failures.append({"filename": relative, "error": "missing in reference folder"})
        for relative in missing_candidate:
            failures.append({"filename": relative, "error": "missing in candidate folder"})

        if reference_files and candidate_files:
            try:
                if args.fid_mode == "inception":
                    real_features = inception_features(args.folder, args.max_files)
                    candidate_features = inception_features(args.candidate_folder, args.max_files)
                else:
                    real_features = statistical_features(args.folder, args.max_files)
                    candidate_features = statistical_features(args.candidate_folder, args.max_files)
                dataset_metrics = {
                    "fid": frechet_distance(real_features, candidate_features),
                    "kid": polynomial_mmd(real_features, candidate_features),
                    "fid_feature_mode": args.fid_mode,
                    "fid_real_feature_count": int(real_features.shape[0]),
                    "fid_candidate_feature_count": int(candidate_features.shape[0]),
                }
            except Exception as exc:
                dataset_metrics = {"fid_error": str(exc), "fid_feature_mode": args.fid_mode}
        else:
            dataset_metrics = {}
    if not rows:
        raise SystemExit(
            "No NIfTI files could be matched and evaluated. "
            f"Matched={len(rows)}, failures={len(failures)}"
        )

    write_csv(csv_path, rows)
    metric_names = [key for key in rows[0].keys() if key != "filename"]
    result = {
        "mode": "paired" if args.candidate_folder is not None else "no_reference",
        "reference_folder": str(args.folder),
        "candidate_folder": str(args.candidate_folder) if args.candidate_folder is not None else None,
        "matched_evaluated": len(rows),
        "failures": failures,
        "summary": summarize(rows, metric_names),
    }
    if args.candidate_folder is not None:
        result["dataset_metrics"] = dataset_metrics

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print(json.dumps(result, indent=2))
    print(f"\nPer-file CSV: {csv_path}")
    print(f"Summary JSON: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
