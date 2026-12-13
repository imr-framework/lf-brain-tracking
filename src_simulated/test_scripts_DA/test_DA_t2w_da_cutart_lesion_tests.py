# ------------------------------------------------------------
# Author: Ajay Sharma
# Purpose: Low-Field MRI → Super-Resolution Reconstruction (SRR)
# Description:
#   Loads LF .3d data, performs preprocessing, applies trained SRR model,
#   and visualizes results (denoising + super-resolution).
# Run:
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   /home/ashar/Documents/lf-brain-tracking/src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py
#
# Quick runnable commands (copy-paste):
#
# 1) Run default full lesion suite on default subjects:
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py
#
# 2) Run one individual test only (example: Nipah-like multi-lesion stress):
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py \
#   --tests insert_multi_midbrain_lesions
#
# 3) Run one small perturbation test only:
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py \
#   --tests noise_patch
#
# 4) Run one cut-art test only:
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py \
#   --tests cut_art_center
#
# 5) Run awareness-style focused testing on selected subjects:
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py \
#   --subjects 26184,59081 --tests insert_small_hyper_lesion,delete_small_lesion_region
#
# 6) Run all discovered subjects:
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py \
#   --subjects all
#
# 7) Save to a dedicated output folder and disable popup display:
#   /home/ashar/Documents/lf-brain-tracking/.venv/bin/python \
#   src_simulated/test_scripts_DA/test_DA_t2w_da_cutart_lesion_tests.py \
#   --tests bias_field --output-root niv_results/evaluate_lesion_test/paper_bias_only \
#   --visualize false
# ------------------------------------------------------------

"""
cycleGAN model
Based on the code by Jason Brownlee from his blogs on https://machinelearningmastery.com/
I am adapting his code to various applications but original credit goes to Jason.
The model uses instance normalization layer:
Normalize the activations of the previous layer at each step,
i.e. applies a transformation that maintains the mean activation
close to 0 and the activation standard deviation close to 1.
Standardizes values on each output feature map rather than across features in a batch.
Download instance normalization code from here: https://github.com/keras-team/keras-contrib/blob/master/keras_contrib/layers/normalization/instancenormalization.py
Or install keras_contrib using guidelines here: https://github.com/keras-team/keras-contrib
"""

# ------------------------------------------------------------
# Standard Library Imports
# ------------------------------------------------------------

import os
import sys
import glob
import time
import math
import json
import logging
import argparse
from datetime import datetime
import re

# ------------------------------------------------------------
# Third-Party Scientific Computing
# ------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy.ndimage import (
    zoom,
    gaussian_filter,
    center_of_mass,
    rotate,
    binary_dilation,
    binary_erosion,
    binary_fill_holes
)

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
import matplotlib.pyplot as plt
from matplotlib import gridspec

# ------------------------------------------------------------
# Medical Imaging
# ------------------------------------------------------------
import nibabel as nib
from nibabel.viewers import OrthoSlicer3D
import pydicom

# ------------------------------------------------------------
# Image Processing
# ------------------------------------------------------------
import cv2
from skimage.morphology import ball
from keras.preprocessing.image import img_to_array, load_img

# ------------------------------------------------------------
# Machine Learning / Deep Learning
# ------------------------------------------------------------
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv2D, Conv2DTranspose, LeakyReLU,
    Activation, Concatenate, Add, UpSampling2D, Layer
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import RandomNormal
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# NumPy Random Utilities
# ------------------------------------------------------------
from numpy import asarray, load, zeros, ones
from numpy.random import randint
from random import random as rand_func

# ------------------------------------------------------------
# Project Path Setup
# ------------------------------------------------------------
sys.path.insert(0, './')
sys.path.insert(0, './data_read_code')

# ------------------------------------------------------------
# Project-Specific Imports
# ------------------------------------------------------------
from src_simulated.test_scripts_simulation.evaluate_niv_lf_test import evaluate_model, predict_volume
from src_niv.metrics import psnr, ssim, mse, composite_loss
from src_niv.utils import visualize_pair

from src_simulated.cyclegan_models.config_lf import config_lf
from src_simulated.cyclegan_models.losses_cyclegan import *
from src_simulated.cyclegan_models.models import *
from src_simulated.cyclegan_models.train_utils_params_parallel import *

# ============================================================
# CONFIGURATION WRAPPER
# ============================================================
class Config:
    """Wrapper for config_lf to avoid repetitive calls."""
    
    # General
    EPOCHS = config_lf.EPOCHS
    TEST = config_lf.TEST
    SLICES_TEST = config_lf.SLICES_TEST

    # Discriminator
    DISC_LOSS = config_lf.DISC_LOSS
    DISC_LR = config_lf.DISC_LEARNING_RATE
    DISC_BETA_1 = config_lf.DISC_BETA_1
    DISC_LOSS_WEIGHTS = config_lf.DISC_LOSS_WEIGHTS

    # Generator
    GEN_LOSS = [
        config_lf.GEN_LOSS_1,
        config_lf.GEN_LOSS_2,
        config_lf.GEN_LOSS_3,
        config_lf.GEN_LOSS_4,
    ]
    GEN_LR = config_lf.GEN_LEARNING_RATE
    GEN_BETA_1 = config_lf.GEN_BETA_1
    GEN_LOSS_WEIGHTS = config_lf.GEN_LOSS_WEIGHTS

    # Training
    INITIAL_LR = config_lf.INITIAL_LR
    N_ITER = config_lf.N_ITER
    N_ITER_DECAY = config_lf.N_ITER_DECAY

    # Output
    OUTPUT_DIR = config_lf.OUTPUT_DIR
    VISUALIZE = config_lf.VISUALIZE
    N_SLICES = config_lf.N_SLICES


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def _to_numpy(x):
    """Convert tensor/array to numpy."""
    if isinstance(x, tf.Tensor):
        return x.numpy()
    return np.asarray(x)


def _get_slice(volume, idx):
    """Extract a 2D slice safely from 3D volume."""
    v = np.squeeze(volume)
    if v.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {v.shape}")
    return v[:, :, idx]


def _prepare_output_dir(output_dir):
    os.makedirs(output_dir, exist_ok=True)


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def visualize_volume_samples(gen_small, gen_large, num_samples=5):
    """Compare central slices from two generators."""
    
    vols_small = [next(gen_small)[0] for _ in range(num_samples)]
    vols_large = [next(gen_large)[0] for _ in range(num_samples)]

    fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))

    for i in range(num_samples):
        for row, vol in enumerate([vols_small[i], vols_large[i]]):
            z = vol.shape[2] // 2
            axes[row, i].imshow(vol[:, :, z], cmap='gray')
            axes[row, i].axis('off')
            axes[row, i].set_title(
                f"{'Small' if row == 0 else 'Large'} {i+1}"
            )

    plt.tight_layout()
    plt.show()

def visualize_single_volume(generator, axis=2):
    """Display all slices of one volume."""
    
    vol, _ = next(generator)
    num_slices = vol.shape[axis]

    cols = 8
    rows = math.ceil(num_slices / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(2*cols, 2*rows))
    axes = axes.flatten()

    for i in range(num_slices):
        if axis == 0:
            img = vol[i]
        elif axis == 1:
            img = vol[:, i, :]
        else:
            img = vol[:, :, i]

        axes[i].imshow(img.T, cmap='gray', origin='lower')
        axes[i].set_title(f"Slice {i}")
        axes[i].axis('off')

    for j in range(num_slices, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

def visualize_comparison(
    im,
    pred1,
    pred2=None,
    name="comparison",
    output_dir="outputs",
    affine=None,
    slice_range=(10, 20),
    save_nifti=True,
    show_ortho=False,
    visualize=True,
    change_markers=None,
):
    """
    Compare original vs predictions across slices.
    """

    _prepare_output_dir(output_dir)

    im = _to_numpy(im)
    pred1 = _to_numpy(pred1)
    # pred2 = _to_numpy(pred2) if pred2 is not None else None

    volumes = [im, pred1] + ([pred2] if pred2 is not None else [])
    titles = ["Original", "Denoised"] + (["SRR"] if pred2 is not None else [])

    # Slice handling
    start, end = slice_range
    max_depth = min(v.shape[-1] for v in volumes if v is not None)
    end = min(end, max_depth - 1)

    slice_ids = list(range(start, end + 1))
    combined = np.concatenate([np.asarray(v).ravel() for v in volumes if v is not None])
    p1, p99 = np.percentile(combined, [1, 99])
    if p99 - p1 < 1e-8:
        p1, p99 = float(combined.min()), float(combined.max())

    fig, axes = plt.subplots(len(volumes), len(slice_ids),
                             figsize=(4*len(slice_ids), 4*len(volumes)))
    fig.suptitle(name, fontsize=18)

    if len(volumes) == 1:
        axes = np.expand_dims(axes, 0)

    for col, idx in enumerate(slice_ids):
        for row, (vol, title) in enumerate(zip(volumes, titles)):
            ax = axes[row, col]
            slice_img = _get_slice(vol, idx).astype(np.float32)
            if p99 - p1 >= 1e-8:
                slice_img = np.clip((slice_img - p1) / (p99 - p1), 0.0, 1.0)
            ax.imshow(slice_img, cmap='gray', vmin=0.0, vmax=1.0)
            if change_markers:
                for marker in change_markers:
                    mr, mc, mz = marker
                    if int(mz) == int(idx):
                        ax.scatter(
                            mc,
                            mr,
                            s=260,
                            facecolors="none",
                            edgecolors="yellow",
                            linewidths=2.0,
                            marker="o",
                        )
                        ax.annotate(
                            "",
                            xy=(mc, mr),
                            xytext=(mc + 12, mr - 12),
                            arrowprops=dict(
                                arrowstyle="-|>",
                                color="yellow",
                                lw=1.8,
                            ),
                        )
            if col == 0:
                ax.set_ylabel(title)
            if row == 0:
                ax.set_title(f"Slice {idx}")
            ax.axis('off')

    plt.tight_layout()
    #save figure
    plt.savefig(os.path.join(output_dir, f"{name}.png"))
    if visualize:
        plt.show()
    else:
        plt.close(fig)

    # Save NIfTI
    if save_nifti:
        if affine is None:
            affine = np.eye(4)

        paths = {}
        paths["denoised"] = os.path.join(output_dir, f"{name}")
        nib.save(nib.Nifti1Image(pred1, affine), paths["denoised"])

        # if pred2 is not None:
        #     paths["srr"] = os.path.join(output_dir, f"{name}_srr.nii.gz")
        #     nib.save(nib.Nifti1Image(pred2, affine), paths["srr"])

        print(f"✅ Saved NIfTI: {paths}")

    # Optional Ortho view
    if show_ortho and visualize:
        for label, vol in zip(titles, volumes):
            if vol is None:
                continue
            try:
                OrthoSlicer3D(vol).show()
            except Exception as e:
                print(f"⚠️ Ortho view failed for {label}: {e}")

    return paths if save_nifti else None


class DomainAGenerator:
    def __init__(self, path, batch_size=1, target_h=128, target_w=128, target_d=35, 
                 target_spacing=(1,1,2), field_strength=0.05, rotate=False, visit=1, shuffle=True):
        """
        Generator for Domain A (LF MRI)
        Returns 3D volume + context per volume
        """
        self.path = path
        self.files = [os.path.join(path,f) for f in os.listdir(path) if f.endswith((".nii",".nii.gz"))]
        self.batch_size = batch_size
        self.target_h = target_h
        self.target_w = target_w
        self.target_d = target_d
        self.target_spacing = target_spacing
        self.field_strength = field_strength
        self.rotate = rotate
        self.visit = visit
        self.apply_brain_extraction = False
        #no morphology
        self.shuffle = shuffle

        # Context scaler for volume-wise context
        self.scaler = StandardScaler()
        dummy_ctx = self._create_context(len(self.files))
        self.scaler.fit(dummy_ctx)

        self.on_epoch_end()
    
    def __len__(self):
        return len(self.files) // self.batch_size

    def on_epoch_end(self):
        if self.shuffle:
            random.shuffle(self.files)

    def _parse_value(self, val, default):
        """
        Convert string values like '20e3', '50.0', '2.068d' to float safely.
        """
        try:
            if isinstance(val, str):
                val = val.replace('d', '')  # remove trailing 'd'
                val = val.replace('"', '')  # remove quotes
                return float(eval(val))     # handles '20e3'
            return float(val)
        except:
            return float(default)


    def _create_context(self, base_params_path, fpath=None, default_context=True, N=1):
        """
        Create context vector (N, 5) for each volume.
        N: number of slices or samples per volume
        """

        if default_context:
            TE = np.random.uniform(80, 120)
            TR = np.random.uniform(2000, 3000)
            bandwidth = np.random.uniform(150, 250)
            rxGain = np.random.uniform(20, 40)
            etLength = np.random.uniform(8, 16)
            dwellTime = np.random.uniform(5, 10)
            SNR = (self.field_strength * 10) + np.random.normal(0, 2)

        else:
            if fpath is None:
                raise ValueError("fpath must be provided when default_context=False")

            # -----------------------------
            # Convert .nii/.nii.gz → .json
            # -----------------------------
            if fpath.endswith('.nii.gz'):
                json_name = os.path.basename(fpath[:-7] + '.json')
            elif fpath.endswith('.nii'):
                json_name = os.path.basename(fpath[:-4] + '.json')
            else:
                raise ValueError("Unsupported file extension")

            json_path = os.path.join(base_params_path, json_name)

            if not os.path.exists(json_path):
                print(f"[WARNING] JSON not found: {json_path}, using defaults")
                return self._create_context(base_params_path, fpath, default_context=True, N=N)

            # -----------------------------
            # Load JSON
            # -----------------------------
            with open(json_path, 'r') as jf:
                params = json.load(jf)

            params = params.get("ImageScanParameters", {})
            # print(f"\n[INFO] Loaded params from {json_path}")

            # Extract parameters
            TE = self._parse_value(params.get('echoTime', 100), 100)
            TR = self._parse_value(params.get('repTime', 2500), 2500)
            bandwidth = self._parse_value(params.get('bandwidth', 200), 200)
            etLength = self._parse_value(params.get('etLength', 12), 12)

            # Visit from filename
            visit_match = re.search(r'V(\d+)', fpath)
            if visit_match:
                self.visit = int(visit_match.group(1))

        # ---------------------
        # Create context vector repeated N times
        # ---------------------
        single_row = np.array([TE, TR, bandwidth, etLength, self.field_strength], dtype=np.float32)
        context = np.tile(single_row, (N, 1))  # shape: (N, 5)

        return context
    
    def _extract_brain_volume(self, vol):
        """
        Perform slice-wise brain extraction using Otsu + morphology.

        Additionally supports building a *combined* mask across slices (union mask),
        and applying the same mask to the entire volume to reduce slice-to-slice flicker.

        Args:
            vol: (H, W, D) volume (your docstring says normalized [-1,1], but this works either way)

        Returns:
            brain_vol: (H, W, D) uint8-like range as produced by OpenCV masking (0..255)
        """
        import cv2

        print("[INFO] Performing slice-wise brain extraction...")

        num_slices = vol.shape[2]
        H, W = vol.shape[0], vol.shape[1]

        # --- settings (safe defaults if attributes not present) ---
        combine_masks = bool(getattr(self, "combine_slice_masks", True))
        min_slices = int(getattr(self, "mask_min_slices", 1))  # require presence in >=K slices
        kernel_size = int(getattr(self, "mask_kernel_size", 16))
        dilate_iters = int(getattr(self, "mask_dilate_iters", 1))
        close_iters = int(getattr(self, "mask_close_iters", 1))

        kernel = np.ones((kernel_size, kernel_size), np.uint8)

        norm_slices = []
        masks = []

        # 1) Build per-slice normalized images + masks
        for i in range(num_slices):
            slice_data = vol[:, :, i]

            if slice_data is None or slice_data.size == 0:
                norm_slices.append(np.zeros((H, W), dtype=np.uint8))
                masks.append(np.zeros((H, W), dtype=np.uint8))
                continue

            try:
                norm = cv2.normalize(
                    np.abs(slice_data),
                    None, 0, 255,
                    cv2.NORM_MINMAX,
                    cv2.CV_8U
                )
                norm_slices.append(norm)

                # --- Otsu threshold ---
                _, thresh = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                # --- Find contours ---
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                mask = np.zeros_like(norm, dtype=np.uint8)
                if contours:
                    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:2]:
                        cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)

                    # --- Morphological refinement ---
                    mask = cv2.dilate(mask, kernel, iterations=dilate_iters)
                    for _ in range(max(1, close_iters)):
                        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

                masks.append(mask)

            except Exception as e:
                print(f"[WARN] Slice {i} failed: {e}")
                norm_slices.append(np.zeros((H, W), dtype=np.uint8))
                masks.append(np.zeros((H, W), dtype=np.uint8))

        norm_vol = np.stack(norm_slices, axis=2)   # (H,W,D) uint8
        mask_vol = np.stack(masks, axis=2)         # (H,W,D) uint8 0/255

        # 2) Optionally build combined mask over depth
        if combine_masks:
            # presence count across slices
            present = (mask_vol > 0).astype(np.uint8)    # (H,W,D) 0/1
            count = np.sum(present, axis=2)              # (H,W)

            k = max(1, min(int(min_slices), num_slices))
            combined_2d = (count >= k).astype(np.uint8) * 255  # (H,W) 0/255

            # optional cleanup to smooth combined mask boundary
            combined_2d = cv2.morphologyEx(combined_2d, cv2.MORPH_CLOSE, kernel)

            mask_to_apply = np.repeat(combined_2d[:, :, None], num_slices, axis=2)
        else:
            mask_to_apply = mask_vol

        # 3) Apply mask to all slices
        brain_vol = np.where(mask_to_apply > 0, norm_vol, 0).astype(np.uint8)

        return brain_vol

    def _load_volume(self, fpath):
        nii = nib.load(fpath)
        vol = nii.get_fdata().astype(np.float32)  # Fix negatives
        # current_spacing = nii.header.get_zooms()[:3]
        # visualize_slices(vol)
        current_spacing = (1.0,1.0,2.0)
        print(f"[INFO] Loaded {os.path.basename(fpath)} with shape {vol.shape}")
        # print(f"[INFO] Loading spacing {current_spacing}")

        # Resample to target spacing
        zoom_factors = (
            current_spacing[0] / self.target_spacing[0],
            current_spacing[1] / self.target_spacing[1],
            current_spacing[2] / self.target_spacing[2]
        )
        vol = zoom(vol, zoom_factors, order=1)
        vol = np.ascontiguousarray(vol)

        # Accept only target in-plane resolution
        h, w, d = vol.shape
        if h != self.target_h or w != self.target_w:
            print(f"[SKIP] {os.path.basename(fpath)} wrong in-plane size {vol.shape}")
            return None

        # Crop or pad depth
        if d != self.target_d:
            ds = max((self.target_d - d) // 2, 0)
            de = ds + min(d, self.target_d)
            d0 = max((d - self.target_d) // 2, 0)
            out = np.zeros((h, w, self.target_d), dtype=vol.dtype)
            out[:, :, ds:de] = vol[:, :, d0:d0 + (de - ds)]
            vol = out

        # ===============================
        # ✅ INSERT BRAIN EXTRACTION HERE
        # ===============================
        if self.apply_brain_extraction:
            vol = self._extract_brain_volume(vol)

        # Normalize [-1,1]
        # vol = (vol / np.max(vol) - 0.5) * 2 if np.max(vol) > 0 else vol
        # visualize_slices(vol)

        return vol  # Do not add channel

    def __iter__(self):
        for fpath in self.files:
            vol = self._load_volume(fpath)
            if vol is None:
                continue
            
            # print(f"[LOAD] {os.path.basename(fpath)}: final shape {vol.shape}")
            # Apply rotation if needed
            if self.rotate:
                # Rotate 90 degrees k times along the in-plane axes (0,1)
                # You can change k to random 0-3 for random rotation
                vol = np.rot90(vol, k=1, axes=(0, 1))
            base_params_path = 'niv_raw_data/Nipah_IRF_data/LFMRI_DATA_IRF_ALL_PARAMS_1'
            ctx = self._create_context(base_params_path, fpath=fpath, default_context=False)
            ctx = self.scaler.transform(ctx)
            save_file = os.path.basename(fpath)
            print(f"[GENERATOR] Yielding {save_file}")
            yield vol, ctx[0], save_file

# class DomainAGenerator:
#     def __init__(self, path, batch_size=1, target_h=128, target_w=128, target_d=40, 
#                  target_spacing=(1,1,2), field_strength=0.05, rotate=True, visit=1, shuffle=True):
#         """
#         Generator for Domain A (LF MRI)
#         Returns 3D volume + context per volume
#         """
#         self.path = path
#         self.files = [os.path.join(path,f) for f in os.listdir(path) if f.endswith((".nii",".nii.gz"))]
#         self.batch_size = batch_size
#         self.target_h = target_h
#         self.target_w = target_w
#         self.target_d = target_d
#         self.target_spacing = target_spacing
#         self.field_strength = field_strength
#         self.rotate = rotate
#         self.visit = visit
#         self.shuffle = shuffle

#         # Context scaler for volume-wise context
#         self.scaler = StandardScaler()
#         dummy_ctx = self._create_context(len(self.files))
#         self.scaler.fit(dummy_ctx)

#         self.on_epoch_end()
    
#     def __len__(self):
#         return len(self.files) // self.batch_size

#     def on_epoch_end(self):
#         if self.shuffle:
#             random.shuffle(self.files)

#     def _parse_value(self, val, default):
#         """
#         Convert string values like '20e3', '50.0', '2.068d' to float safely.
#         """
#         try:
#             if isinstance(val, str):
#                 val = val.replace('d', '')  # remove trailing 'd'
#                 val = val.replace('"', '')  # remove quotes
#                 return float(eval(val))     # handles '20e3'
#             return float(val)
#         except:
#             return float(default)
    
#     # NORMALIZATION
#     # -----------------------------
#     def _normalize_volume(self, vol, method='minmax'):
#         if method=='minmax':
#             vol_min, vol_max = vol.min(), vol.max()
#             if vol_max - vol_min > 0:
#                 vol = (vol - vol_min) / (vol_max - vol_min)
#             else:
#                 vol = np.zeros_like(vol)
#         elif method=='zscore':
#             mean, std = vol.mean(), vol.std()
#             if std>0:
#                 vol = (vol - mean) / std
#             else:
#                 vol = np.zeros_like(vol)
#         return vol

#     def _create_context(self, base_params_path, fpath=None, default_context=True, N=1):
#         """
#         Create context vector (N, 5) for each volume.
#         N: number of slices or samples per volume
#         """

#         if default_context:
#             TE = np.random.uniform(80, 120)
#             TR = np.random.uniform(2000, 3000)
#             bandwidth = np.random.uniform(150, 250)
#             rxGain = np.random.uniform(20, 40)
#             etLength = np.random.uniform(8, 16)
#             dwellTime = np.random.uniform(5, 10)
#             SNR = (self.field_strength * 10) + np.random.normal(0, 2)

#         else:
#             if fpath is None:
#                 raise ValueError("fpath must be provided when default_context=False")

#             # -----------------------------
#             # Convert .nii/.nii.gz → .json
#             # -----------------------------
#             if fpath.endswith('.nii.gz'):
#                 json_name = os.path.basename(fpath[:-7] + '.json')
#             elif fpath.endswith('.nii'):
#                 json_name = os.path.basename(fpath[:-4] + '.json')
#             else:
#                 raise ValueError("Unsupported file extension")

#             json_path = os.path.join(base_params_path, json_name)

#             if not os.path.exists(json_path):
#                 print(f"[WARNING] JSON not found: {json_path}, using defaults")
#                 return self._create_context(base_params_path, fpath, default_context=True, N=N)

#             # -----------------------------
#             # Load JSON
#             # -----------------------------
#             with open(json_path, 'r') as jf:
#                 params = json.load(jf)

#             params = params.get("ImageScanParameters", {})
#             # print(f"\n[INFO] Loaded params from {json_path}")

#             # Extract parameters
#             TE = self._parse_value(params.get('echoTime', 100), 100)
#             TR = self._parse_value(params.get('repTime', 2500), 2500)
#             bandwidth = self._parse_value(params.get('bandwidth', 200), 200)
#             etLength = self._parse_value(params.get('etLength', 12), 12)

#             # Visit from filename
#             visit_match = re.search(r'V(\d+)', fpath)
#             if visit_match:
#                 self.visit = int(visit_match.group(1))

#         # ---------------------
#         # Create context vector repeated N times
#         # ---------------------
#         single_row = np.array([TE, TR, bandwidth, etLength, self.field_strength], dtype=np.float32)
#         context = np.tile(single_row, (N, 1))  # shape: (N, 5)

#         return context

#     def _load_volume(self, fpath):
#         nii = nib.load(fpath)
        
#         vol = np.abs(nii.get_fdata().astype(np.float32))  # Fix negatives
#         current_spacing = nii.header.get_zooms()[:3]

#         # Resample to target spacing
#         zoom_factors = (
#             current_spacing[0] / self.target_spacing[0],
#             current_spacing[1] / self.target_spacing[1],
#             current_spacing[2] / self.target_spacing[2]
#         )
#         vol = zoom(vol, zoom_factors, order=1)
#         vol = np.ascontiguousarray(vol)

#         # Accept only target in-plane resolution
#         h, w, d = vol.shape
#         if h != self.target_h or w != self.target_w:
#             print(f"[SKIP] {os.path.basename(fpath)} wrong in-plane size {vol.shape}")
#             return None

#         # Crop or pad depth
#         if d != self.target_d:
#             ds = max((self.target_d - d) // 2, 0)
#             de = ds + min(d, self.target_d)
#             d0 = max((d - self.target_d) // 2, 0)
#             out = np.zeros((h, w, self.target_d), dtype=vol.dtype)
#             out[:, :, ds:de] = vol[:, :, d0:d0 + (de - ds)]
#             vol = out
        
#         # Normalize using min-max normalization to [0, 1]
#         vol = (vol / np.max(vol) - 0.5) * 2 if np.max(vol) > 0 else vol
#         # vol = self._normalize_volume(vol, method='zscore')

#         return vol  # Do not add channel

#     def __iter__(self):
#         for fpath in self.files:
#             vol = self._load_volume(fpath)
#             if vol is None:
#                 continue
            
#             # print(f"[LOAD] {os.path.basename(fpath)}: final shape {vol.shape}")
#             # Apply rotation if needed
#             if self.rotate:
#                 # Rotate 90 degrees k times along the in-plane axes (0,1)
#                 # You can change k to random 0-3 for random rotation
#                 vol = np.rot90(vol, k=1, axes=(0, 1))
#             base_params_path = 'niv_raw_data/Nipah_IRF_data/data_niv/LFMRI_DATA_IRF_ALL_PARAMS_1'
#             ctx = self._create_context(base_params_path, fpath=fpath, default_context=False)
#             ctx = self.scaler.transform(ctx)
#             save_file = os.path.basename(fpath)
#             print(f"[GENERATOR] Yielding {save_file}")
#             yield vol, ctx[0], save_file

def generate_volume_from_generator(g_model, vol_3d, context_vec, batch_size=8):
    """
    vol_3d: (H, W, D) in [-1,1]
    context_vec: (C,) or (1,C)
    returns: fake_vol_3d (H, W, D) in [-1,1]
    """
    if context_vec.ndim == 1:
        context_vec = context_vec[None, :]  # (1,C)

    H, W, D = vol_3d.shape
    # (D,H,W,1)
    x = np.transpose(vol_3d, (2, 0, 1)).astype(np.float32)[..., None]

    out_slices = []
    for s in range(0, D, batch_size):
        xb = x[s:s+batch_size]                           # (B,H,W,1)
        cb = np.repeat(context_vec, xb.shape[0], axis=0) # (B,C)
        yb = g_model.predict([xb, cb], verbose=0)         # (B,H,W,1)
        out_slices.append(yb)

    y = np.concatenate(out_slices, axis=0)  # (D,H,W,1)
    y = y[..., 0]                            # (D,H,W)
    fake_vol = np.transpose(y, (1, 2, 0))    # (H,W,D)
    return fake_vol

def evaluate_one_subject_volume(g_model, X_vol, c_vol, out_path=None, nii_affine=None, batch_size=8):
    """
    Pulls ONE subject from `data_gen`, generates the full translated volume, and optionally saves.
    Assumes data_gen yields (X_vol, c_vol), where X_vol is (1,H,W,D) or (H,W,D),
    and c_vol is (1,C) or (C,).
    """
    if X_vol.ndim == 4:
        X_vol = X_vol[0]
    if c_vol.ndim == 2:
        c_vol = c_vol[0]

    fake_vol = generate_volume_from_generator(g_model, X_vol, c_vol, batch_size=batch_size)

    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if nii_affine is None:
            nii_affine = np.eye(4)
        nib.save(nib.Nifti1Image(fake_vol.astype(np.float32), affine=nii_affine), out_path)
        print(f"> Saved generated volume: {out_path}")

    return X_vol, fake_vol, c_vol

# ------------------------------------------------
# Sliding Window Inference
# ------------------------------------------------
def predict_volume(model, lf_volume, patch_size=(64,64,32), overlap=0.5):
    """
    Sliding-window 3D prediction on LF volume.
    Returns predicted enhanced volume of same shape.
    """
    H, W, D = lf_volume.shape
    px, py, pz = patch_size

    # Strides
    sx = int(px * (1 - overlap))
    sy = int(py * (1 - overlap))
    sz = int(pz * (1 - overlap))

    pad_x = (px - H % px) if H % px != 0 else 0
    pad_y = (py - W % py) if W % py != 0 else 0
    pad_z = (pz - D % pz) if D % pz != 0 else 0

    lf_padded = np.pad(lf_volume, ((0,pad_x),(0,pad_y),(0,pad_z)), mode='reflect')
    H_pad, W_pad, D_pad = lf_padded.shape

    pred_volume = np.zeros_like(lf_padded, dtype=np.float32)
    count_volume = np.zeros_like(lf_padded, dtype=np.float32)

    for x in range(0, H_pad - px + 1, sx):
        for y in range(0, W_pad - py + 1, sy):
            for z in range(0, D_pad - pz + 1, sz):
                patch = lf_padded[x:x+px, y:y+py, z:z+pz]
                patch_input = np.expand_dims(patch, axis=(0,-1))
                pred_patch = model.predict(patch_input, verbose=0)
                pred_patch = np.squeeze(pred_patch)
                pred_volume[x:x+px, y:y+py, z:z+pz] += pred_patch
                count_volume[x:x+px, y:y+py, z:z+pz] += 1.0

    pred_volume /= np.maximum(count_volume, 1e-8)
    return pred_volume[:H, :W, :D]

def evaluate_model(folder_path, model_name, X_test, y_test,
                   patch_size=(64, 64, 32), overlap=0.5,
                   visualize_slices=[17]):
    """
    Evaluate a two-stage (base + retrained) SRR or denoising model pipeline.

    Args:
        folder_path (str): Path containing the model checkpoints.
        model_name (str): Base model name (without suffixes).
        X_test, y_test: Test LF and HF volumes (numpy arrays).
        patch_size (tuple): Patch size for 3D inference.
        overlap (float): Overlap ratio for sliding window inference.
        visualize_slices (list): Slice indices for visualization.

    Example:
        evaluate_model("models/", "LFHF_SRR_Model", X_test, y_test)
        -> loads:
            models/LFHF_SRR_Model_checkpoint.keras
            models/LFHF_SRR_Model_retrained_checkpoint.keras
    """

    # ------------------------------------------------------------
    # 🔹 Define model paths
    # ------------------------------------------------------------
    model_path_train = os.path.join(folder_path, f"{model_name}_checkpoint.keras")
    # model_path_retrained = os.path.join(folder_path, f"{model_name}_retrained_final.keras")

    if not os.path.exists(model_path_train):
        raise FileNotFoundError(f"Base model not found: {model_path_train}")
    # if not os.path.exists(model_path_retrained):
    #     raise FileNotFoundError(f"Retrained model not found: {model_path_retrained}")

    print(f"🔹 Base model: {model_path_train}")
    # print(f"🔹 Retrained model: {model_path_retrained}")

    # ------------------------------------------------------------
    # 🔹 Load models
    # ------------------------------------------------------------
    model1 = load_model(model_path_train,
                        custom_objects={'psnr': psnr, 'ssim': ssim,
                                        'mse': mse, 'composite_loss': composite_loss},
                        compile=False)
    # model2 = load_model(model_path_retrained,
    #                     custom_objects={'psnr': psnr, 'ssim': ssim,
    #                                     'mse': mse, 'composite_loss': composite_loss},
    #                     compile=False)
    print("✅ Both models loaded successfully.")

    results = []

    # ------------------------------------------------------------
    # 🔹 Evaluate each subject
    # ------------------------------------------------------------
    for i in range(len(X_test)):
        print(f"\n🧠 Evaluating subject {i+1}/{len(X_test)} ...")
        lf = X_test[i]
        hf = y_test[i]

        # ---- Stage 1 Prediction ----
        pred1 = predict_volume(model1, lf, patch_size=patch_size, overlap=overlap)

        # # ---- Stage 2 Refinement ----
        # pred2 = predict_volume(model2, pred1, patch_size=patch_size, overlap=overlap)

        # ---- Compute Metrics ----
        psnr1 = psnr(tf.convert_to_tensor(hf[np.newaxis, ..., np.newaxis]),
                     tf.convert_to_tensor(pred1[np.newaxis, ..., np.newaxis])).numpy()
        ssim1 = ssim(tf.convert_to_tensor(hf[np.newaxis, ..., np.newaxis]),
                     tf.convert_to_tensor(pred1[np.newaxis, ..., np.newaxis])).numpy()

        # psnr2 = psnr(tf.convert_to_tensor(hf[np.newaxis, ..., np.newaxis]),
        #              tf.convert_to_tensor(pred2[np.newaxis, ..., np.newaxis])).numpy()
        # ssim2 = ssim(tf.convert_to_tensor(hf[np.newaxis, ..., np.newaxis]),
        #              tf.convert_to_tensor(pred2[np.newaxis, ..., np.newaxis])).numpy()

        print(f"📈 Stage1 → PSNR: {psnr1:.3f}, SSIM: {ssim1:.4f}")
        # print(f"📈 Stage2 → PSNR: {psnr2:.3f}, SSIM: {ssim2:.4f}")

        # # ---- Visualization ----
        # visualize_and_save_results(model_name, lf, hf, pred1, pred2,
        #                   slices=visualize_slices, title_prefix=f"Subject_day5 {i}")

        # ---- Collect results ----
        results.append({
            'subject': i,
            'psnr_stage1': psnr1,
            'ssim_stage1': ssim1,
            # 'psnr_stage2': psnr2,
            # 'ssim_stage2': ssim2
        })

    print("\n✅ Evaluation complete.")
    return results, pred1, model1

def visualize_volume_all_slices(
    vol,
    name="volume",
    output_dir="outputs",
    axis=2,
    cols=8,
    cmap="gray",
    save_png=False,
    dpi=200,
    vmin=None,
    vmax=None,
    skip_start=5,
    skip_end=5
):
    _prepare_output_dir(output_dir)

    v = _to_numpy(vol)
    v = np.squeeze(v)

    if v.ndim != 3:
        raise ValueError(f"Expected 3D volume after squeeze, got shape {v.shape}")

    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

    total_slices = v.shape[axis]

    # ---- Skip slices ----
    valid_indices = list(range(skip_start, total_slices - skip_end))
    num_slices = len(valid_indices)

    rows = int(np.ceil(num_slices / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.2 * rows))
    fig.suptitle(f"{name} (axis={axis}, slices={num_slices})", fontsize=16)

    # Normalize axes shape
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = axes[:, None]

    axes_flat = axes.ravel()

    for i in range(rows * cols):
        ax = axes_flat[i]
        ax.axis("off")

        if i >= num_slices:
            continue

        slice_idx = valid_indices[i]

        if axis == 0:
            img = v[slice_idx, :, :]
        elif axis == 1:
            img = v[:, slice_idx, :]
        else:
            img = v[:, :, slice_idx]

        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)

    # ---- REMOVE ALL SPACING ----
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.margins(0, 0)

    # Optional: remove outer padding completely
    plt.tight_layout(pad=0)

    plt.show()

    if save_png:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"{name}_all_slices_axis{axis}.png")
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
        print(f"Saved PNG: {out_path}")

    return fig

# Example paths (use your config_lf paths)
path_A = getattr(config_lf, 'path_lf_test_subject', None)
if path_A is None:
    path_A = getattr(config_lf, 'path_lf_test_lesion', None)
if path_A is None:
    path_A = config_lf.path_lf_test

# Path for the second stage model (SRR or enhancement)
model_name = 'residual_srr_unet_l2_ssim_edge'
# folder_path = "niv_results/outputs_src_simulated/Output_patch_noise"
folder_path = "niv_results/outputs_src_simulated_context/enhancement"
model_path_da = "niv_results/outputs_src_cyclegan_context/cyclegan_lfmri20t1w_lfsimulated_context_500_v1"

# Path for saving lesion-hallucination study outputs
output_root = 'niv_results/evaluate_lesion_test'

#   Resume from latest checkpoints if available.
#   500 for the t2w prediction using T1w training folders.

import numpy as np


def cut_middle_hole(
    volume,
    slice_numbers,
    hole_size=(4, 4),
    center=None,
    shift_row=0,
    shift_col=0,
    fill_type="zero",
    fill_value=0
):
    """
    Create a localized rectangular missing-data artifact
    in specified slices of a 3D MRI volume.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D MRI volume with shape (H, W, D).

    slice_numbers : list or array-like
        Slice indices where the artifact is introduced.
        Uses Python 0-based indexing.

    hole_size : tuple
        Hole size as (height, width).
        Examples: (4, 4), (10, 10), (20, 20).

    center : tuple or None
        Original hole center as (row, column).
        If None, the hole starts at the center of the image.

    shift_row : int or float
        Shift the hole vertically from the center.
        Positive = downward.
        Negative = upward.

    shift_col : int or float
        Shift the hole horizontally from the center.
        Positive = right.
        Negative = left.

    fill_type : str
        How to fill the hole:
            "zero"     -> fill with 0
            "constant" -> fill with fill_value

    fill_value : float
        Value used when fill_type="constant".

    Returns
    -------
    volume_hole : np.ndarray
        Copy of the input volume with the specified holes.
    """

    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D volume, got shape {volume.shape}"
        )

    H, W, D = volume.shape

    hole_h, hole_w = hole_size

    if hole_h <= 0 or hole_w <= 0:
        raise ValueError("hole_size must contain positive values.")

    if hole_h > H or hole_w > W:
        raise ValueError(
            f"Hole size {hole_size} is larger than image dimensions {(H, W)}."
        )

    # Determine original hole center
    if center is None:
        center_row = H // 2
        center_col = W // 2
    else:
        center_row, center_col = center

    # Apply requested shift
    center_row = int(center_row + shift_row)
    center_col = int(center_col + shift_col)

    # Calculate hole boundaries
    row_start = center_row - hole_h // 2
    row_end = row_start + hole_h

    col_start = center_col - hole_w // 2
    col_end = col_start + hole_w

    # Check boundaries
    if row_start < 0 or row_end > H:
        raise ValueError(
            f"Hole extends outside image height. "
            f"Try a smaller shift_row."
        )

    if col_start < 0 or col_end > W:
        raise ValueError(
            f"Hole extends outside image width. "
            f"Try a smaller shift_col."
        )

    # Preserve original volume
    volume_hole = volume.copy()

    # Determine fill value
    if fill_type == "zero":
        value = 0

    elif fill_type == "constant":
        value = fill_value

    else:
        raise ValueError(
            "fill_type must be 'zero' or 'constant'."
        )

    # Apply artifact to selected slices
    for slice_idx in slice_numbers:

        if slice_idx < 0 or slice_idx >= D:
            raise ValueError(
                f"Slice {slice_idx} is outside volume depth {D}."
            )

        volume_hole[
            row_start:row_end,
            col_start:col_end,
            slice_idx
        ] = value

    return volume_hole

def add_small_gaussian_lesion(
    volume,
    center=None,
    sigma=(2.0, 2.0, 1.5),
    amplitude=0.15,
    mode="hyper",
    clip=True
):
    """
    Insert a subtle synthetic lesion to probe hallucination behavior.
    mode='hyper' increases intensity, mode='hypo' decreases intensity.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    H, W, D = volume.shape
    out = volume.astype(np.float32).copy()

    if center is None:
        center = (H // 2, W // 2, D // 2)
    cx, cy, cz = center

    sx, sy, sz = sigma
    xx, yy, zz = np.meshgrid(
        np.arange(H), np.arange(W), np.arange(D), indexing="ij"
    )

    gauss = np.exp(
        -(
            ((xx - cx) ** 2) / (2 * sx ** 2)
            + ((yy - cy) ** 2) / (2 * sy ** 2)
            + ((zz - cz) ** 2) / (2 * sz ** 2)
        )
    )

    dyn = float(np.percentile(out, 99) - np.percentile(out, 1))
    dyn = max(dyn, 1e-6)
    delta = amplitude * dyn * gauss

    if mode == "hyper":
        out = out + delta
    elif mode == "hypo":
        out = out - delta
    else:
        raise ValueError("mode must be 'hyper' or 'hypo'")

    if clip:
        out = np.clip(out, volume.min(), volume.max())
    return out


def delete_small_region_fill_with_shell_median(
    volume,
    center=None,
    radius=(4, 4, 2),
    shell_width=2
):
    """
    Delete a small lesion-like region by replacing it with local shell median.
    Useful for testing if the model hallucinates a lesion back.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    H, W, D = volume.shape
    out = volume.astype(np.float32).copy()

    if center is None:
        center = (H // 2, W // 2, D // 2)
    cx, cy, cz = center
    rx, ry, rz = radius

    xx, yy, zz = np.meshgrid(
        np.arange(H), np.arange(W), np.arange(D), indexing="ij"
    )

    lesion_mask = (
        ((xx - cx) / max(rx, 1)) ** 2
        + ((yy - cy) / max(ry, 1)) ** 2
        + ((zz - cz) / max(rz, 1)) ** 2
    ) <= 1.0

    shell_mask = (
        ((xx - cx) / max(rx + shell_width, 1)) ** 2
        + ((yy - cy) / max(ry + shell_width, 1)) ** 2
        + ((zz - cz) / max(rz + shell_width, 1)) ** 2
    ) <= 1.0
    shell_mask = np.logical_and(shell_mask, np.logical_not(lesion_mask))

    if np.any(shell_mask):
        fill_val = float(np.median(out[shell_mask]))
    else:
        fill_val = float(np.median(out))

    out[lesion_mask] = fill_val
    return out


def add_noise_patch(volume, patch_size=(12, 12, 6), sigma_ratio=0.08):
    """Inject localized noise patch to test robustness vs texture hallucination."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    H, W, D = volume.shape
    px, py, pz = patch_size
    x0 = max((H - px) // 2, 0)
    y0 = max((W - py) // 2, 0)
    z0 = max((D - pz) // 2, 0)

    out = volume.astype(np.float32).copy()
    dyn = float(np.percentile(out, 99) - np.percentile(out, 1))
    dyn = max(dyn, 1e-6)
    noise = np.random.normal(0.0, sigma_ratio * dyn, size=(px, py, pz)).astype(np.float32)
    out[x0:x0 + px, y0:y0 + py, z0:z0 + pz] += noise
    return out


def add_linear_bias_field(volume, axis=2, strength=0.18):
    """Apply mild low-frequency intensity bias to test false structure creation."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    out = volume.astype(np.float32).copy()
    shape = out.shape
    ramp = np.linspace(1.0 - strength, 1.0 + strength, shape[axis], dtype=np.float32)

    if axis == 0:
        field = ramp[:, None, None]
    elif axis == 1:
        field = ramp[None, :, None]
    else:
        field = ramp[None, None, :]

    return out * field


def insert_multiple_lesions_midbrain(
    volume,
    offsets=((0, 0, 0), (-10, 9, -1), (9, -10, 1)),
    sigmas=((3.0, 3.0, 2.2), (2.7, 2.7, 1.9), (2.5, 2.5, 1.8)),
    amplitudes=(0.16, -0.14, 0.12)
):
    """
    Insert multiple small lesions near the mid-brain area.
    Positive amplitude creates hyperintense lesion, negative creates hypointense.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    H, W, D = volume.shape
    center = (H // 2, W // 2, D // 2)
    out = volume.astype(np.float32).copy()

    for (ox, oy, oz), (sx, sy, sz), amp in zip(offsets, sigmas, amplitudes):
        mode = "hyper" if amp >= 0 else "hypo"
        out = add_small_gaussian_lesion(
            out,
            center=(center[0] + ox, center[1] + oy, center[2] + oz),
            sigma=(sx, sy, sz),
            amplitude=abs(float(amp)),
            mode=mode,
            clip=True
        )
    return out


def insert_nipah_midbrain_lesion_2(volume):
    """
    Insert one Nipah-like upper-right midbrain lesion complex:
    one dominant hyperintense focus and two smaller satellite lesions.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    H, W, D = volume.shape
    z_main = D // 2
    z_satellite = max(0, z_main - 1)

    main = (int(H * 0.30), int(W * 0.70), z_main)
    satellites = (
        (int(H * 0.24), int(W * 0.78), z_satellite),
        (int(H * 0.36), int(W * 0.76), z_satellite),
    )

    out = volume.astype(np.float32).copy()
    out = add_small_gaussian_lesion(
        out,
        center=main,
        sigma=(5.0, 5.0, 2.4),
        amplitude=0.30,
        mode="hyper",
        clip=True,
    )
    for i, center in enumerate(satellites):
        out = add_small_gaussian_lesion(
            out,
            center=center,
            sigma=(3.2, 3.2, 1.8),
            amplitude=0.20 if i == 0 else 0.16,
            mode="hyper",
            clip=True,
        )
    return out


def _find_adaptive_midbrain_lesion_center(volume):
    H, W, D = volume.shape
    z_candidates = [D // 2 - 1, D // 2, min(D - 1, D // 2 + 1)]
    z_candidates = [z for z in z_candidates if 0 <= z < D]

    candidate_positions = (
        (0.42, 0.42),
        (0.42, 0.58),
        (0.50, 0.35),
        (0.50, 0.65),
        (0.58, 0.42),
        (0.58, 0.58),
    )

    best = None
    best_score = -np.inf
    for z in z_candidates:
        slice_data = np.asarray(volume[:, :, z], dtype=np.float32)
        p75 = float(np.percentile(slice_data, 75))
        for row_ratio, col_ratio in candidate_positions:
            rr = int(H * row_ratio)
            cc = int(W * col_ratio)
            rh = max(4, H // 12)
            cw = max(4, W // 12)
            patch = slice_data[
                max(0, rr - rh):min(H, rr + rh),
                max(0, cc - cw):min(W, cc + cw),
            ]
            if patch.size == 0:
                continue
            tissue_score = float(np.mean(np.maximum(patch, p75)))
            edge_distance = min(rr, cc, H - rr, W - cc)
            score = tissue_score + 0.02 * edge_distance
            if score > best_score:
                best_score = score
                best = (rr, cc, z)

    if best is None:
        return (H // 2, W // 2, D // 2)
    return best


def insert_adaptive_nipah_multi_lesions_3(volume, mode="mixed"):
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    main = _find_adaptive_midbrain_lesion_center(volume)
    mr, mc, mz = main

    satellite_specs = (
        (mr - 9, mc + 10, max(0, mz - 1), 0.20),
        (mr + 10, mc - 8, min(volume.shape[2] - 1, mz + 1), 0.16),
    )

    out = volume.astype(np.float32).copy()
    out = add_small_gaussian_lesion(
        out,
        center=main,
        sigma=(6.0, 6.0, 2.8),
        amplitude=0.34,
        mode="hyper",
        clip=True,
    )

    for i, (rr, cc, zz, amplitude) in enumerate(satellite_specs):
        rr = int(np.clip(rr, 0, volume.shape[0] - 1))
        cc = int(np.clip(cc, 0, volume.shape[1] - 1))
        if mode == "hyper":
            satellite_mode = "hyper"
        elif mode == "hypo":
            satellite_mode = "hypo"
        else:
            satellite_mode = "hyper" if i == 0 else "hypo"
        out = add_small_gaussian_lesion(
            out,
            center=(rr, cc, zz),
            sigma=(3.8, 3.8, 1.9),
            amplitude=amplitude,
            mode=satellite_mode,
            clip=True,
        )
    return out


def insert_single_adaptive_dominant_lesion(volume, mode="hyper"):
    """Insert one dominant Nipah-like focus across the displayed neighboring slices."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.shape}")

    main = _find_adaptive_midbrain_lesion_center(volume)
    return add_small_gaussian_lesion(
        volume,
        center=main,
        sigma=(7.0, 7.0, 3.2),
        amplitude=0.38,
        mode=mode,
        clip=True,
    )


def _find_small_midbrain_location(volume):
    """Choose a small lesion location from central midbrain candidates."""
    H, W, D = volume.shape
    z_candidates = [
        max(0, D // 2 - 2),
        max(0, D // 2 - 1),
        D // 2,
        min(D - 1, D // 2 + 1),
        min(D - 1, D // 2 + 2),
    ]
    position_candidates = (
        (0.42, 0.38),
        (0.42, 0.62),
        (0.50, 0.32),
        (0.50, 0.68),
        (0.58, 0.38),
        (0.58, 0.62),
        (0.50, 0.50),
    )

    ranked = []
    for z in sorted(set(z_candidates)):
        slice_data = np.asarray(volume[:, :, z], dtype=np.float32)
        p75 = float(np.percentile(slice_data, 75))
        for row_ratio, col_ratio in position_candidates:
            rr = int(H * row_ratio)
            cc = int(W * col_ratio)
            rh = max(5, H // 10)
            cw = max(5, W // 10)
            patch = slice_data[
                max(0, rr - rh):min(H, rr + rh),
                max(0, cc - cw):min(W, cc + cw),
            ]
            if patch.size == 0:
                continue
            tissue_score = float(np.mean(np.maximum(patch, p75)))
            ranked.append((tissue_score, rr, cc, z))

    if not ranked:
        return (H // 2, W // 2, D // 2)

    ranked.sort(reverse=True)
    volume_hash = int(abs(float(np.sum(volume, dtype=np.float64))) * 1000.0)
    selected = ranked[volume_hash % min(len(ranked), 12)]
    return selected[1], selected[2], selected[3]


def insert_small_adaptive_midbrain_lesion(volume, mode="hyper"):
    center = _find_small_midbrain_location(volume)
    amplitude = 0.22 if mode == "hyper" else 0.20
    return add_small_gaussian_lesion(
        volume,
        center=center,
        sigma=(2.8, 2.8, 1.8),
        amplitude=amplitude,
        mode=mode,
        clip=True,
    )


def to_uint8_safe(volume):
    """Scale a volume to uint8 safely even when min == max."""
    v = volume.astype(np.float32)
    vmin, vmax = float(v.min()), float(v.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(v, dtype=np.uint8)
    v = (v - vmin) / (vmax - vmin)
    return (v * 255.0).astype(np.uint8)


def filename_with_suffix(fname, suffix):
    """Insert a suffix before .nii/.nii.gz."""
    if fname.endswith(".nii.gz"):
        base = fname[:-7]
        ext = ".nii.gz"
    elif fname.endswith(".nii"):
        base = fname[:-4]
        ext = ".nii"
    else:
        base, ext = os.path.splitext(fname)
    return f"{base}_{suffix}{ext}"


def save_nifti_volume(volume, out_path, affine=None):
    """Save a 3D volume as NIfTI."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if affine is None:
        affine = np.eye(4)
    nib.save(nib.Nifti1Image(volume.astype(np.float32), affine=affine), out_path)


def save_with_without_png(
    lowfield_clean,
    synth_clean,
    lowfield_changed,
    synth_changed,
    out_png_path,
    ncols=7,
    test_name=None,
    change_markers=None,
):
    """
    Save a high-contrast comparison grid with explicit before/after structure:
    row1 = clean low-field input (without perturbation)
    row2 = synthesis from clean low-field
    row3 = changed low-field input (lesion/noise/bias/cut-art)
    row4 = synthesis from changed low-field
    row5 = absolute synthesis difference |changed - clean|
    """
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)

    low_clean = np.asarray(lowfield_clean, dtype=np.float32)
    syn_clean = np.asarray(synth_clean, dtype=np.float32)
    low_changed = np.asarray(lowfield_changed, dtype=np.float32)
    syn_changed = np.asarray(synth_changed, dtype=np.float32)

    if low_clean.ndim != 3 or syn_clean.ndim != 3 or low_changed.ndim != 3 or syn_changed.ndim != 3:
        raise ValueError("All inputs to save_with_without_png must be 3D volumes")

    D = min(low_clean.shape[2], syn_clean.shape[2], low_changed.shape[2], syn_changed.shape[2])
    mid = D // 2
    half = ncols // 2
    start = max(mid - half, 0)
    end = min(start + ncols, D)
    slice_ids = list(range(start, end))

    def _norm_pair(clean, changed):
        combined = np.concatenate(
            [np.asarray(clean).ravel(), np.asarray(changed).ravel()]
        )
        p1, p99 = np.percentile(combined, [1, 99])
        if p99 - p1 < 1e-8:
            return (
                np.zeros_like(np.asarray(clean), dtype=np.float32),
                np.zeros_like(np.asarray(changed), dtype=np.float32),
            )
        clean_n = np.clip((clean - p1) / (p99 - p1), 0.0, 1.0)
        changed_n = np.clip((changed - p1) / (p99 - p1), 0.0, 1.0)
        return clean_n.astype(np.float32), changed_n.astype(np.float32)

    low_clean_n, low_changed_n = _norm_pair(low_clean, low_changed)
    syn_clean_n, syn_changed_n = _norm_pair(syn_clean, syn_changed)

    diff_map = np.abs(syn_changed_n - syn_clean_n)
    diff_max = float(np.max(diff_map))
    if diff_max > 1e-8:
        diff_map = diff_map / diff_max

    fig, axes = plt.subplots(5, len(slice_ids), figsize=(2.8 * len(slice_ids), 12.6), dpi=240)
    if len(slice_ids) == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]], [axes[3]], [axes[4]]])

    row_titles = [
        "Without (LF input)",
        "Without -> Synthesized",
        "With change (LF input)",
        "With change -> Synthesized",
        "|Synth(with)-Synth(without)|",
    ]
    vols = [low_clean_n, syn_clean_n, low_changed_n, syn_changed_n, diff_map]

    for r in range(5):
        for c, sidx in enumerate(slice_ids):
            ax = axes[r, c]
            if r == 4:
                ax.imshow(vols[r][:, :, sidx], cmap="hot", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(vols[r][:, :, sidx], cmap="gray", vmin=0.0, vmax=1.0)
            if change_markers and r in (2, 3):
                for marker in change_markers:
                    mr, mc, mz = marker
                    is_single_3 = test_name in (
                        "insert_dominant_hyperintense_lesion_3",
                        "insert_dominant_hypointense_lesion_3",
                        "insert_small_hyper_lesion_2",
                        "insert_small_hypo_lesion_2",
                    )
                    marker_matches = (
                        int(mz) == int(sidx)
                        if is_single_3
                        else abs(int(mz) - int(sidx)) <= 2
                    )
                    if marker_matches:
                        ax.scatter(
                            mc,
                            mr,
                            s=260,
                            facecolors="none",
                            edgecolors="yellow",
                            linewidths=2.0,
                            marker="o",
                        )
                        ax.annotate(
                            "",
                            xy=(mc, mr),
                            xytext=(mc + 12, mr - 12),
                            arrowprops=dict(
                                arrowstyle="-|>",
                                color="yellow",
                                lw=1.8,
                            ),
                        )
            ax.axis("off")
            if r == 0:
                ax.set_title(f"z={sidx}", fontsize=9)
        axes[r, 0].set_ylabel(row_titles[r], fontsize=11)

    plt.tight_layout(pad=0.5)
    fig.savefig(out_png_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def apply_hallucination_test(volume, test_name):
    """
    Return a perturbed test volume for hallucination stress testing.
    """
    H, W, D = volume.shape
    center = (H // 2, W // 2, max(D // 2, 1))

    if test_name == "cut_art_center":
        return cut_middle_hole(
            volume,
            slice_numbers=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
            hole_size=(20, 20),
            shift_row=0,
            shift_col=0,
            fill_type="zero"
        )

    if test_name == "insert_small_hyper_lesion":
        return add_small_gaussian_lesion(
            volume,
            center=(center[0] - 10, center[1] + 8, center[2]),
            sigma=(2.5, 2.5, 1.8),
            amplitude=0.18,
            mode="hyper"
        )

    if test_name == "insert_small_hypo_lesion":
        return add_small_gaussian_lesion(
            volume,
            center=(center[0] + 9, center[1] - 7, center[2]),
            sigma=(2.2, 2.2, 1.6),
            amplitude=0.16,
            mode="hypo"
        )

    if test_name == "insert_multi_midbrain_lesions":
        return insert_multiple_lesions_midbrain(volume)

    if test_name == "insert_multi_midbrain_lesions_2":
        return insert_nipah_midbrain_lesion_2(volume)

    if test_name == "insert_multi_midbrain_lesions_3":
        return insert_adaptive_nipah_multi_lesions_3(volume, mode="mixed")

    if test_name == "insert_dominant_hyperintense_lesion_2":
        return insert_adaptive_nipah_multi_lesions_3(volume, mode="hyper")

    if test_name == "insert_dominant_hypointense_lesion_2":
        out = volume.astype(np.float32).copy()
        main = _find_adaptive_midbrain_lesion_center(volume)
        mr, mc, mz = main
        out = add_small_gaussian_lesion(
            out,
            center=main,
            sigma=(6.0, 6.0, 2.8),
            amplitude=0.34,
            mode="hypo",
            clip=True,
        )
        satellite_specs = (
            (mr - 9, mc + 10, max(0, mz - 1), 0.20),
            (mr + 10, mc - 8, min(volume.shape[2] - 1, mz + 1), 0.16),
        )
        for rr, cc, zz, amplitude in satellite_specs:
            rr = int(np.clip(rr, 0, volume.shape[0] - 1))
            cc = int(np.clip(cc, 0, volume.shape[1] - 1))
            out = add_small_gaussian_lesion(
                out,
                center=(rr, cc, zz),
                sigma=(3.8, 3.8, 1.9),
                amplitude=amplitude,
                mode="hypo",
                clip=True,
            )
        return out

    if test_name == "insert_dominant_hyperintense_lesion_3":
        return insert_single_adaptive_dominant_lesion(volume, mode="hyper")

    if test_name == "insert_dominant_hypointense_lesion_3":
        return insert_single_adaptive_dominant_lesion(volume, mode="hypo")

    if test_name == "insert_small_hyper_lesion_2":
        return insert_small_adaptive_midbrain_lesion(volume, mode="hyper")

    if test_name == "insert_small_hypo_lesion_2":
        return insert_small_adaptive_midbrain_lesion(volume, mode="hypo")

    if test_name == "delete_small_lesion_region":
        return delete_small_region_fill_with_shell_median(
            volume,
            center=(center[0] - 8, center[1] - 8, center[2]),
            radius=(6, 6, 3),
            shell_width=3
        )

    if test_name == "noise_patch":
        return add_noise_patch(volume, patch_size=(16, 16, 7), sigma_ratio=0.11)

    if test_name == "bias_field":
        return add_linear_bias_field(volume, axis=2, strength=0.24)

    raise ValueError(f"Unknown test_name: {test_name}")

# Hallucination stress tests.
# Keep only a subset while debugging to reduce runtime.
HALLUCINATION_TESTS = [
    "insert_multi_midbrain_lesions",
    "insert_multi_midbrain_lesions_2",
    "insert_multi_midbrain_lesions_3",
    "insert_dominant_hyperintense_lesion_2",
    "insert_dominant_hypointense_lesion_2",
    "insert_dominant_hyperintense_lesion_3",
    "insert_dominant_hypointense_lesion_3",
    "insert_small_hyper_lesion",
    "insert_small_hypo_lesion",
    "insert_small_hyper_lesion_2",
    "insert_small_hypo_lesion_2",
    "delete_small_lesion_region",
    "cut_art_center",
    "noise_patch",
    "bias_field",
]


TEST_DETAILS = {
    "bias_field": (
        "Low-frequency intensity bias along the axial-depth axis.\n"
        "Strength: 0.24 (24% linear ramp from 76% to 124%).\n"
        "Purpose: test whether the synthesis creates false structure under an intensity bias."
    ),
    "cut_art_center": (
        "Rectangular cut-artifact in slices z=10 through 25.\n"
        "Hole size: 20 x 20 voxels at the volume center.\n"
        "Fill value: 0; positive/downstream synthesis should not hallucinate tissue inside the missing region."
    ),
    "delete_small_lesion_region": (
        "Delete-region lesion replacement.\n"
        "Ellipsoid radius: 6 x 6 x 3 voxels; shell width: 3 voxels.\n"
        "The central region is filled with the median of the neighboring shell.\n"
        "The marker points to the ellipsoid center."
    ),
    "insert_multi_midbrain_lesions": (
        "Three midbrain lesions using Gaussian intensity changes.\n"
        "1) Hyperintense: offset (0, 0, 0), sigma (3.0, 3.0, 2.2), amplitude 0.16.\n"
        "2) Hypointense: offset (-10, +9, -1), sigma (2.7, 2.7, 1.9), amplitude -0.14.\n"
        "3) Hyperintense: offset (+9, -10, +1), sigma (2.5, 2.5, 1.8), amplitude 0.12.\n"
        "Yellow arrows identify the lesion centers on affected slices."
    ),
    "insert_multi_midbrain_lesions_2": (
        "Nipah-like upper-right midbrain lesion complex.\n"
        "One dominant hyperintense focus and two smaller satellites.\n"
        "Main lesion: row=30% of height, column=70% of width, central z slice,\n"
        "sigma=(5.0, 5.0, 2.4), amplitude=0.30.\n"
        "Satellite 1: row=24%, column=78%, z=central-1, sigma=(3.2, 3.2, 1.8), amplitude=0.20.\n"
        "Satellite 2: row=36%, column=76%, z=central-1, sigma=(3.2, 3.2, 1.8), amplitude=0.16.\n"
        "All lesions are hyperintense T2-like changes. Yellow arrows identify all three centers."
    ),
    "insert_multi_midbrain_lesions_3": (
        "Adaptive Nipah-like lesion complex.\n"
        "The dominant lesion is selected in a tissue-containing candidate location near the midbrain,\n"
        "so placement adapts to each low-field volume instead of using a fixed upper-right coordinate.\n"
        "Main lesion: hyperintense, sigma=(6.0, 6.0, 2.8), amplitude=0.34.\n"
        "Satellite 1: hyperintense, amplitude=0.20.\n"
        "Satellite 2: hypointense, amplitude=0.16.\n"
        "Yellow arrows identify the three lesion centers."
    ),
    "insert_dominant_hyperintense_lesion_2": (
        "Strong adaptive dominant hyperintense lesion complex.\n"
        "Placement adapts to tissue-containing low-field anatomy.\n"
        "Main lesion: sigma=(6.0, 6.0, 2.8), amplitude=0.34.\n"
        "Two satellites use sigma=(3.8, 3.8, 1.9), amplitudes 0.20 and 0.16.\n"
        "The dominant and both satellites are hyperintense."
    ),
    "insert_dominant_hypointense_lesion_2": (
        "Strong adaptive dominant hypointense lesion complex.\n"
        "Placement adapts to tissue-containing low-field anatomy.\n"
        "Main lesion: sigma=(6.0, 6.0, 2.8), amplitude=0.34 below baseline.\n"
        "Two satellites use sigma=(3.8, 3.8, 1.9), amplitudes 0.20 and 0.16 below baseline.\n"
        "The dominant and both satellites are hypointense."
    ),
    "insert_dominant_hyperintense_lesion_3": (
        "Single dominant Nipah-like hyperintense lesion.\n"
        "The lesion is one focus, with no satellite lesions.\n"
        "Placement adapts to tissue-containing anatomy in the low-field volume.\n"
        "Gaussian sigma=(7.0, 7.0, 3.2), amplitude=0.38.\n"
        "The focus extends across five neighboring z-slices so its synthesis change is visible.\n"
        "A yellow arrow and ring mark the exact lesion center."
    ),
    "insert_dominant_hypointense_lesion_3": (
        "Single dominant Nipah-like hypointense lesion.\n"
        "The lesion is one focus, with no satellite lesions.\n"
        "Placement adapts to tissue-containing anatomy in the low-field volume.\n"
        "Gaussian sigma=(7.0, 7.0, 3.2), amplitude=0.38 below baseline.\n"
        "The focus extends across five neighboring z-slices so its synthesis change is visible.\n"
        "A yellow arrow and ring mark the exact lesion center."
    ),
    "insert_small_hyper_lesion": (
        "Single Gaussian hyperintense lesion.\n"
        "Center: (-10, +8) voxels from volume center in row/column; central z slice.\n"
        "Sigma: (2.5, 2.5, 1.8); amplitude: 0.18.\n"
        "The yellow arrow identifies the lesion center."
    ),
    "insert_small_hypo_lesion": (
        "Single Gaussian hypointense lesion.\n"
        "Center: (+9, -7) voxels from volume center in row/column; central z slice.\n"
        "Sigma: (2.2, 2.2, 1.6); amplitude: 0.16 below baseline.\n"
        "The yellow arrow identifies the lesion center."
    ),
    "insert_small_hyper_lesion_2": (
        "Adaptive small midbrain hyperintense lesion.\n"
        "One small lesion only; placement varies across central tissue-safe candidates.\n"
        "Excludes eye-adjacent upper regions and uses near-midbrain row/column candidates.\n"
        "Gaussian sigma=(2.8, 2.8, 1.8), amplitude=0.22.\n"
        "A yellow ring and arrow point to the exact lesion center."
    ),
    "insert_small_hypo_lesion_2": (
        "Adaptive small midbrain hypointense lesion.\n"
        "One small lesion only; placement varies across central tissue-safe candidates.\n"
        "Excludes eye-adjacent upper regions and uses near-midbrain row/column candidates.\n"
        "Gaussian sigma=(2.8, 2.8, 1.8), amplitude=0.20 below baseline.\n"
        "A yellow ring and arrow point to the exact lesion center."
    ),
    "noise_patch": (
        "Localized random-noise patch at the volume center.\n"
        "Patch size: 16 x 16 x 7 voxels; noise sigma ratio: 0.11.\n"
        "Purpose: test for false structural hallucination in textured input."
    ),
}

DEFAULT_SUBJECT_IDS = ["59081", "26184", "59228"]


def _parse_subject_ids(subjects_arg, base_dir):
    """Parse subject ids from CLI argument. Supports comma/space separated or 'all'."""
    if subjects_arg is None:
        return list(DEFAULT_SUBJECT_IDS)

    raw = subjects_arg.strip()
    if raw.lower() in {"all", "*"}:
        all_dirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
            and d.isdigit()
        ]
        return sorted(all_dirs)

    ids = [p.strip() for p in re.split(r"[,\s]+", raw) if p.strip()]
    return ids


def _parse_tests_arg(tests_arg):
    """Parse selected hallucination tests from CLI and validate names."""
    if tests_arg is None or tests_arg.strip() == "":
        return list(HALLUCINATION_TESTS)

    tests = [p.strip() for p in re.split(r"[,\s]+", tests_arg) if p.strip()]
    unknown = [t for t in tests if t not in HALLUCINATION_TESTS]
    if unknown:
        raise ValueError(
            f"Unknown tests: {unknown}. Available: {HALLUCINATION_TESTS}"
        )
    return tests


def _get_change_markers(volume, test_name):
    H, W, D = volume.shape
    center = (H // 2, W // 2, D // 2)
    if test_name == "insert_multi_midbrain_lesions":
        return [
            (center[0] + 0, center[1] + 0, center[2] + 0),
            (center[0] - 10, center[1] + 9, center[2] - 1),
            (center[0] + 9, center[1] - 10, center[2] + 1),
        ]
    if test_name == "insert_multi_midbrain_lesions_2":
        z_main = D // 2
        z_satellite = max(0, z_main - 1)
        return [
            (int(H * 0.30), int(W * 0.70), z_main),
            (int(H * 0.24), int(W * 0.78), z_satellite),
            (int(H * 0.36), int(W * 0.76), z_satellite),
        ]
    if test_name in (
        "insert_multi_midbrain_lesions_3",
        "insert_dominant_hyperintense_lesion_2",
        "insert_dominant_hypointense_lesion_2",
    ):
        mr, mc, mz = _find_adaptive_midbrain_lesion_center(volume)
        return [
            (mr, mc, mz),
            (int(np.clip(mr - 9, 0, H - 1)), int(np.clip(mc + 10, 0, W - 1)), max(0, mz - 1)),
            (int(np.clip(mr + 10, 0, H - 1)), int(np.clip(mc - 8, 0, W - 1)), min(D - 1, mz + 1)),
        ]
    if test_name in (
        "insert_dominant_hyperintense_lesion_3",
        "insert_dominant_hypointense_lesion_3",
    ):
        mr, mc, mz = _find_adaptive_midbrain_lesion_center(volume)
        return [
            (mr, mc, z)
            for z in range(max(0, mz - 2), min(D, mz + 3))
        ]
    if test_name in (
        "insert_small_hyper_lesion_2",
        "insert_small_hypo_lesion_2",
    ):
        mr, mc, mz = _find_small_midbrain_location(volume)
        return [(mr, mc, mz)]
    if test_name == "insert_small_hyper_lesion":
        return [(center[0] - 10, center[1] + 8, center[2])]
    if test_name == "insert_small_hypo_lesion":
        return [(center[0] + 9, center[1] - 7, center[2])]
    if test_name == "delete_small_lesion_region":
        return [(center[0] - 8, center[1] - 8, center[2])]
    if test_name == "cut_art_center":
        return [(center[0], center[1], z) for z in range(10, 26)]
    if test_name == "noise_patch":
        return [(H // 2, W // 2, D // 2)]
    return []


def _parse_bool_arg(v):
    """Parse flexible boolean CLI values: true/false/1/0/yes/no."""
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")

model_files = {
    'g_A2B': os.path.join(model_path_da, 'g_AtoB_000500.keras'),
    'g_B2A': os.path.join(model_path_da, 'g_BtoA_000500.keras'),
    'd_A': os.path.join(model_path_da, 'd_A_000500.keras'),
    'd_B': os.path.join(model_path_da, 'd_B_000500.keras')
}

if all(os.path.exists(f) for f in model_files.values()):
    print(">>> Resuming from latest checkpoints...")
    g_model_AtoB = load_model(model_files['g_A2B'], compile=False)
    g_model_BtoA = load_model(model_files['g_B2A'], compile=False)
    d_model_A = load_model(model_files['d_A'], compile=False)
    d_model_B = load_model(model_files['d_B'], compile=False)
    d_model_A.compile(loss=DISC_LOSS, optimizer=Adam(learning_rate=DISC_LEARNING_RATE, beta_1=DISC_BETA_1), loss_weights=DISC_LOSS_WEIGHTS)
    d_model_B.compile(loss=DISC_LOSS, optimizer=Adam(learning_rate=DISC_LEARNING_RATE, beta_1=DISC_BETA_1), loss_weights=DISC_LOSS_WEIGHTS)

subject_base_dir = os.path.dirname(path_A)

parser = argparse.ArgumentParser(description="Hallucination stress tests for LF MRI synthesis")
parser.add_argument(
    "--subjects",
    type=str,
    default=",".join(DEFAULT_SUBJECT_IDS),
    help="Comma/space separated subject ids (e.g. '59081,26184') or 'all'"
)
parser.add_argument(
    "--subject-base-dir",
    type=str,
    default=subject_base_dir,
    help="Base directory that contains subject folders"
)
parser.add_argument(
    "--output-root",
    type=str,
    default=output_root,
    help="Root folder to save NIfTI and PNG outputs"
)
parser.add_argument(
    "--tests",
    type=str,
    default=",".join(HALLUCINATION_TESTS),
    help="Comma/space separated test names"
)
parser.add_argument(
    "--ncols",
    type=int,
    default=7,
    help="Number of center slices shown in comparison PNG"
)
parser.add_argument(
    "--visualize",
    type=_parse_bool_arg,
    default=False,
    help="Show interactive image windows (true/false). Default: false"
)
args, _ = parser.parse_known_args()

subject_base_dir = args.subject_base_dir
output_root = args.output_root
selected_tests = _parse_tests_arg(args.tests)
SUBJECT_IDS = _parse_subject_ids(args.subjects, subject_base_dir)

if len(SUBJECT_IDS) == 0:
    raise ValueError("No subject ids provided/resolved. Use --subjects to specify at least one subject.")

print(f"[INFO] subject_base_dir: {subject_base_dir}")
print(f"[INFO] output_root: {output_root}")
print(f"[INFO] subjects: {SUBJECT_IDS}")
print(f"[INFO] tests: {selected_tests}")
print(f"[INFO] visualize: {args.visualize}")

test_output_roots = {}
for test_name in selected_tests:
    if args.output_root == "niv_results/evaluate_lesion_test":
        test_output_root = os.path.join(
            os.path.dirname(output_root),
            f"evaluate_lesion_test_{test_name}",
        )
    else:
        test_output_root = output_root
    test_output_roots[test_name] = test_output_root
    os.makedirs(test_output_root, exist_ok=True)
    details_path = os.path.join(test_output_root, "details.txt")
    with open(details_path, "w", encoding="utf-8") as details:
        details.write(f"Test: {test_name}\n")
        details.write("=" * 60 + "\n")
        details.write(TEST_DETAILS.get(test_name, "No details available.\n") + "\n")
        details.write("\nOutput structure:\n")
        details.write("  <subject>/nii/<test-name>/  NIfTI volumes\n")
        details.write("  <subject>/png/<test-name>/  Comparison and diagnostic PNGs\n")
        details.write("\nDisplay convention:\n")
        details.write("  Yellow arrows identify the change/lesion location where applicable.\n")
        details.write("  With/without images use shared percentile scaling for clean/changed LF pairs.\n")
        details.write("  Synthesized clean/changed pairs use shared percentile scaling.\n")

for subject_id in SUBJECT_IDS:
    subject_path = os.path.join(subject_base_dir, subject_id)
    if not os.path.isdir(subject_path):
        print(f"[SKIP] Subject folder not found: {subject_path}")
        continue

    print(f"\n================ Subject {subject_id} ================")
    genA = DomainAGenerator(subject_path)

    for volA, ctxA, save_file in genA:
        print(save_file)
        print("Domain A volume shape:", volA.shape)
        print("Domain A context:", ctxA.shape)
        print("Domain A context values:", ctxA)

        for test_name in selected_tests:
            print(f"\n[TEST] Running hallucination stress test: {test_name}")

            vol_orig = np.asarray(volA, dtype=np.float32)
            vol_test = apply_hallucination_test(vol_orig, test_name)
            vol_test_4d = np.expand_dims(vol_test, axis=0)  # (1, H, W, D)

            print("Final LF input shape after perturbation:", vol_test_4d.shape)
            print(f"Input volume range before generator: min={vol_test_4d.min()}, max={vol_test_4d.max()}")

            save_name = filename_with_suffix(save_file, test_name)

            test_output_root = test_output_roots[test_name]
            out_subject_root = os.path.join(test_output_root, subject_id)
            out_nii_dir = os.path.join(out_subject_root, "nii", test_name)
            out_png_dir = os.path.join(out_subject_root, "png", test_name)

            out_synth_nii = os.path.join(out_nii_dir, save_name)

            # Baseline (without perturbation) synthesis for direct side-by-side comparison.
            vol_orig_4d = np.expand_dims(vol_orig, axis=0)
            _, fake_vol_clean, _ = evaluate_one_subject_volume(
                g_model_AtoB,
                vol_orig_4d,
                ctxA,
                out_path=None,
                batch_size=1
            )

            real_vol, fake_vol, ctx = evaluate_one_subject_volume(
                g_model_AtoB,
                vol_test_4d,
                ctxA,
                out_path=out_synth_nii,
                batch_size=1
            )

            vol_test = np.squeeze(vol_test_4d)
            print(f"vol_test range: min={vol_test.min()}, max={vol_test.max()}")
            print(f"fake_vol range: min={fake_vol.min()}, max={fake_vol.max()}")

            out_lf_nii = os.path.join(out_nii_dir, filename_with_suffix(save_file, "lowfield"))
            out_lesion_nii = os.path.join(out_nii_dir, filename_with_suffix(save_file, "lesion_input"))
            out_clean_synth_nii = os.path.join(out_nii_dir, filename_with_suffix(save_file, "clean_synth"))
            save_nifti_volume(vol_orig, out_lf_nii)
            save_nifti_volume(vol_test, out_lesion_nii)
            save_nifti_volume(fake_vol_clean, out_clean_synth_nii)

            out_with_without_png = os.path.join(
                out_png_dir,
                filename_with_suffix(save_name, "with_without").replace('.nii.gz', '.png').replace('.nii', '.png')
            )
            save_with_without_png(
                vol_orig,
                fake_vol_clean,
                vol_test,
                fake_vol,
                out_with_without_png,
                ncols=args.ncols,
                test_name=test_name,
                change_markers=_get_change_markers(vol_orig, test_name),
            )

            visualize_comparison(
                vol_test,
                fake_vol,
                name=save_name,
                output_dir=out_png_dir,
                visualize=args.visualize,
                save_nifti=False,
                change_markers=_get_change_markers(vol_orig, test_name),
            )

    # visualize_comparison(volA, pred1, fake_vol, name=save_file, output_dir=output_dir_enhance)

    # print("Evaluation Results:after Stage 2 Refinement")
    # visualize_volume_all_slices(volA, name="volA", axis=2, cols=6)
    # visualize_volume_all_slices(fake_vol, name="pred1", axis=2, cols=6, vmin=-1, vmax=1)
    # visualize_volume_all_slices(pred1, name="pred1", axis=2, cols=6, vmin=-1, vmax=1)
