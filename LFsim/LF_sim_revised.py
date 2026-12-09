# This file outlines the steps to produce a simulated low-field MRI image from a high-field MRI image.
# It has the following steps:

# 1. Load high field MRI image
# 2. If available, load a low field MRI image for reference
# 3. Derive or assume the SD of the HF MRI image noise
# 4. Extract noise patches from the LF reference image (if available) or from the preloaded LF data for noise
# 5. Compute the target SNR based on the HF image noise and the desired LF image noise
# 6. Iteratively add noise patches to the HF image until the target SNR is reached
# 7. Visualize the results and show the SNR progression
# 8. Save the simulated LF image

from scipy.ndimage import zoom
from colorama import Fore, Style
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import os
import random   
from skimage.util import view_as_windows
from skimage import exposure
from scipy.stats import norm
import warnings
import sys
sys.path.insert(0, './data_read_code')
warnings.filterwarnings("ignore", category=UserWarning)
import argparse
import sys
import logging
from datetime import datetime
import time
import pydicom
from glob import glob
import keaDataProcessing as keaProc
from utils_sim import *
import os
from read_kea3d import kea3d

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LF_sim_worker:
    def __init__(self, hf_path=None, lf_path=None, lf_reference_path=None, target_resolution=[1, 1, 2], output_folder=None):
        self.hf_path = hf_path
        self.lf_path = lf_path
        self.lf_reference_path = lf_reference_path
        self.hf_image = None
        self.lf_image = None
        self.target_resolution = target_resolution  # in mm, can be adjusted based on the LF system
        self.output_folder = output_folder

    def load_hf_dicom_series(self, dicom_folder):

        dicom_files = sorted(glob(os.path.join(dicom_folder, '*.dcm')))
        if not dicom_files:
            logger.error(f"No DICOM files found in {dicom_folder}")
            return None

        slices = [pydicom.dcmread(f) for f in dicom_files]
        slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
        img_shape = list(slices[0].pixel_array.shape)
        img_shape.append(len(slices))
        hf_img = np.zeros(img_shape, dtype=slices[0].pixel_array.dtype)
        for i, s in enumerate(slices):
            hf_img[:, :, i] = s.pixel_array
        self.hf_image = hf_img
        self.hf_og = hf_img.copy()  # keep a copy of the original HF image
        logger.info(f"Loaded HF DICOM series from {dicom_folder} with shape {hf_img.shape}")
        # Also store the pixel spacing and slice thickness
        self.HF_voxel = [float(slices[0].PixelSpacing[0]), float(slices[0].PixelSpacing[1]), float(slices[0].SliceThickness)]
        print(Fore.CYAN + 'Voxel size of HF image: ', self.HF_voxel, Style.RESET_ALL)
        # Estimate the bandwidth from DICOM tags if available
        if 'PixelBandwidth' in slices[0]:
            self.HF_BW = float(slices[0].PixelBandwidth)  # in Hz/pixel
        else:
            self.HF_BW = 600  # Hz/pixel Assume a default value if not available
        
        return hf_img
    
    def circshift_3d(self, lf_image, up_fraction=0.0, left_fraction=0.0, rotation_deg=0.0, axes=(1, 0)):
        """
        Apply circular (wrap-around) shift and optional rotation to a 3D MRI volume.

        Args:
            image (np.ndarray): 3D volume (H, W, D)
            up_fraction (float): Fraction of height to shift vertically.
                                Positive = up, Negative = down.
            left_fraction (float): Fraction of width to shift horizontally.
                                Positive = left, Negative = right.
            rotation_deg (float): Rotation in degrees (applied in-plane).
            axes (tuple): Axes for rotation (default=(1,0) means rotate in x–y plane).

        Returns:
            np.ndarray: Shifted and rotated 3D image.
        """
        shifted = np.copy(lf_image)
        H, W, D = shifted.shape

        # Compute pixel shifts
        shift_y = int(H * up_fraction)
        shift_x = int(W * left_fraction)

        # Apply circular shifts
        if shift_y != 0:
            shifted = np.roll(shifted, -shift_y, axis=0)
        if shift_x != 0:
            shifted = np.roll(shifted, -shift_x, axis=1)

        # Apply rotation if requested
        if rotation_deg != 0:
            shifted = rotate(shifted, rotation_deg, axes=axes, reshape=False, order=1, mode='wrap')

        return shifted
    
    def load_lf_3d_file(self, lf_path):
        if lf_path != 'stored':
            # Assuming .3d is a simple binary float32 file with known dimensions
            # You may need to adapt this to your .3d file format

            sub_folder = os.path.basename(lf_path)
            data_folder = os.path.dirname(lf_path)
            sample_data = kea3d(data_folder=data_folder, sub_folder=sub_folder)
            kspace = sample_data.kspace_gauss_filter
            im = np.abs(np.fft.fftshift(np.fft.fftn((np.fft.fftshift(kspace)))))

            acqu_path = lf_path + '/acqu.par'
            image_path_LF = lf_path + '/data.3d'
            ImageScanParams = keaProc.readPar(acqu_path)

            #print ImageScanParams for debugging
            print(Fore.CYAN + 'LF Image Scan Parameters: ', ImageScanParams, Style.RESET_ALL)
            
            # self.LF_ref_kSpace = keaProc.readKSpace(image_path_LF)
            # LF_acq = np.fft.fftshift(np.fft.fftn(np.fft.fftshift(self.LF_ref_kSpace)))
            
            self.LF_ref_kSpace = kspace
            LF_acq = im
            
            self.LF_ref_im = np.abs(LF_acq)
            self.fov_LF_ref_acq = ImageScanParams.get('FOV')
            self.matrix_LF_ref_acq = LF_acq.shape
            self.res_LF_ref_acq = np.divide(self.fov_LF_ref_acq, self.matrix_LF_ref_acq)
            print(Fore.CYAN + 'Matrix size of acquired Low Field image: ', self.matrix_LF_ref_acq, Style.RESET_ALL)
            print(Fore.CYAN + 'FOV of acquired LF: ', self.fov_LF_ref_acq, Style.RESET_ALL)
            print(Fore.CYAN + 'Resolution of acquired LF: ', self.res_LF_ref_acq, Style.RESET_ALL)

            # num_slices = LF_acq.shape[2]
            # fig, axes = plt.subplots(2, 8, figsize=(20, 8))
            # # fig.suptitle(f'All Axial Slices for {name}\n{subject}\n{Visit_id}\n3DTSE/{subf}', fontsize=16)
            # axes = axes.flatten()

            # for i in range(16):
            #     if i < num_slices:
            #         slice_img = np.flipud(np.abs(LF_acq[:, :, i]).T)
            #         axes[i].imshow(slice_img, cmap='gray')
            #         axes[i].set_title(f'Slice {i + 1}')
            #         axes[i].axis('off')
            #     else:
            #         axes[i].axis('off')

            # plt.tight_layout()
            # # plt.savefig(f'Figures/{subject}/{fig_name}')
            # plt.show()
            # plt.close()

        else: # need to read the LF data from a directory that contains multiple .3d files and concatenate their image spaces to obtain noise patches
            lf_path = 'LFsim/6_data_for_noise/noise_niv'
            # Obtain the voxel and bandwidth information from one of the acqu.par files
            lf_path_acqu = 'LFsim/6_data_for_noise/acqu_niv/acqu1.par'  # This needs to be updated after the noise acquisition experiment
            ImageScanParams = keaProc.readPar(lf_path_acqu)
            self.LF_voxel = [float(ImageScanParams.get('FOVread')) / int(ImageScanParams.get('nrPnts')),
                             float(ImageScanParams.get('FOVphase1')) / int(ImageScanParams.get('nPhase1')),
                             float(ImageScanParams.get('FOVphase2')) / int(ImageScanParams.get('nPhase2'))]
            self.LF_BW = float(ImageScanParams.get('bandwidth')) * 1000 / int(ImageScanParams.get('nrPnts'))  # in Hz/pixel
            print(Fore.CYAN + 'Voxel size of LF image: ', self.LF_voxel, Style.RESET_ALL)
            print(Fore.CYAN + 'Bandwidth of LF image: ', self.LF_BW, Style.RESET_ALL)

            lf_files = sorted(glob(os.path.join(lf_path, '*.3d')))
            # Estimating noise using the repeated acquisitions available from data acquired for noise
            # Read all the .3d files and concatenate the kspace data into one 4D array
            kSpaces = []
            for lf_file in lf_files:
                kSpace = keaProc.readKSpace(lf_file)
                kSpaces.append(kSpace)
            self.kSpaces = np.array(kSpaces)

    def load_data(self):
        if self.hf_path:
            self.load_hf_dicom_series(self.hf_path)
        if self.lf_path:
            self.load_lf_3d_file(self.lf_path)
        if self.lf_reference_path:
            self.load_lf_3d_file(self.lf_reference_path)
            
    def resize_hf_to_target_resolution(self):
        # Compute the target shape based on the target resolution and current voxel size
        target_shape = [
            int(round(self.hf_image.shape[i] * self.HF_voxel[i] / self.target_resolution[i]))
            for i in range(3)
        ]
        zoom_factors = [t / s for t, s in zip(target_shape, self.hf_image.shape)]
        self.hf_image = zoom(self.hf_image, zoom_factors, order=3)  # Using bicubic interpolation
        self.y_train = self.hf_image.copy()  # Save the resized HF image as ground truth for training

        # Now resize the self.hf to match the LF reference image before adding noise
        if self.lf_reference_path:
            target_shape = self.LF_ref_im.shape
            zoom_factors = [t / s for t, s in zip(target_shape, self.hf_image.shape)]
            self.hf_image = zoom(self.hf_image, zoom_factors, order=3)  # Using bicubic interpolation
        print(Fore.GREEN + f'Resized HF image to target shape {target_shape} using zoom factors {zoom_factors}' + Style.RESET_ALL)
        return self.hf_image
    
    def compute_noise(self, visualization=False):
            # Obtain the noise component using the repeated acquisitions available from data acquired for noise
            self.LF_sigma_map = get_noise_LF(self.kSpaces, visualization=visualization)
            print(Fore.GREEN + 'Noise component extracted from LF data' + Style.RESET_ALL)
            self.HF_sigma_map = get_noise_HF(self.LF_sigma_map, self.LF_BW, self.HF_BW, self.LF_voxel, self.HF_voxel)
            self.HF_sigma_map_resized = resize_noise_to_target(self.HF_sigma_map, self.hf_image.shape)
            print(Fore.GREEN + 'Resized HF noise to match HF image shape' + Style.RESET_ALL)
            # Synthesize complex noise map
            self.HF_noise_complex = synthesize_complex_noise_map(self.hf_image.shape, self.HF_sigma_map_resized, seed=0)

    def get_stats(self, image=None):
        if image is None:
            image = self.hf_image
        snr, sig, noise_std, _, _ = estimate_image_snr(image)
        print(Fore.CYAN + f'Image stats - SNR: {snr:.2f}, Signal mean: {sig:.2f}, Noise std: {noise_std:.2f}' + Style.RESET_ALL)
        return snr, sig, noise_std
    
    def add_noise_to_hf_image(self, alpha=0.5, max_iterations=20, snr_tolerance=0.1, visualization =False):
        if self.hf_image is None or self.HF_noise_complex is None:
            logger.error("HF image or noise not loaded.")
            return
        hf_k = get_kspace(self.hf_image)
        hf_k_noisy = hf_k.copy()


        # Initial SNR of the HF image
        initial_snr, signal, noise, signal_mask, noise_mask = estimate_image_snr_thresh(self.hf_image)
        print(Fore.CYAN + f'Initial HF Image SNR: {initial_snr:.2f}' + Style.RESET_ALL)

        lf_sim_target_snr, _, _, _, _ = estimate_image_snr_thresh(self.LF_ref_im)
        print(Fore.CYAN + f'Target LF Image SNR (from reference LF image): {lf_sim_target_snr:.2f}' + Style.RESET_ALL)

        current_snr = initial_snr
        iteration = 0
        snr_progression = [current_snr]

        while abs(current_snr - lf_sim_target_snr) > snr_tolerance and iteration < max_iterations:
            # Add a fraction of the noise to the k-space
            # noise = alpha * self.HF_noise_complex  # Should we add the same noise repeatedly or different noise each time?
            noise = alpha * synthesize_complex_noise_map(self.hf_image.shape, self.HF_sigma_map_resized, seed=iteration)
            hf_k_noisy = hf_k_noisy + noise
            im_noisy = np.abs(get_im(hf_k_noisy))
            current_snr, _, _, _, _ = estimate_image_snr(im_noisy, signal_mask, noise_mask)
            self.im_noisy = im_noisy
            snr_progression.append(current_snr)
            iteration += 1
            print(Fore.YELLOW + f'Iteration {iteration}: Current SNR: {current_snr:.2f}' + Style.RESET_ALL)

            if visualization and (iteration % 50 == 0 or iteration == max_iterations or abs(current_snr - lf_sim_target_snr) <= snr_tolerance):
                mid_slice_hf = self.y_train.shape[2] // 2
                mid_slice_lf = self.LF_ref_im.shape[2] // 2
                mid_slice_lf_noisy = im_noisy.shape[2] // 2
                fig, axs = plt.subplots(1, 3, figsize=(15, 5))
                axs[0].imshow(self.y_train[:, :, mid_slice_hf], cmap='gray')
                axs[0].set_title('Clean HF (mid slice)')
                axs[0].axis('off')
                axs[1].imshow(im_noisy[:, :, mid_slice_lf_noisy], cmap='gray')
                axs[1].set_title(f'Noisy HF (iter {iteration})')
                axs[1].axis('off')
                axs[2].imshow(self.LF_ref_im[:, :, mid_slice_lf], cmap='gray')
                axs[2].set_title('Reference LF (mid slice)')
                axs[2].axis('off')
                plt.suptitle(f'Iteration {iteration}: SNR={current_snr:.2f} (Target: {lf_sim_target_snr:.2f})')
                plt.tight_layout()
                plt.show()
    
    def visualize_central_slices(self):
        fig, axs = plt.subplots(1, 6, figsize=(20, 6))
        titles = ['Original HF (hf_og)', 'Resized HF (y_train)', 'Noisy LF Sim (im_noisy)', 'Upsampled LF Sim (x_train)', 'Upsampled reference LF (US_LF_ref_im)','Reference LF (LF_ref_im)']
        
        # Resize the LF_ref_im to match the x_train shape for visualization
        if self.LF_ref_im.shape != self.x_train.shape:
            lf_ref_resized = zoom(np.abs(self.LF_ref_im), 
                                  [t / s for t, s in zip(self.x_train.shape, self.LF_ref_im.shape)], 
                                  order=3)
            print(Fore.GREEN + f'Resized LF reference image for visualization to shape {lf_ref_resized.shape}' + Style.RESET_ALL)
        
        images = [
            self.hf_og[:, :, 50], # hardcoded for a particular anatomy slice; also check slice # 40
            self.y_train[:, :, 17], # hardcoded for a particular anatomy slice; also check slice # 14
            self.im_noisy[:, :, 7], # hardcoded for a particular anatomy slice; also check slice # 5
            self.x_train[:, :, 18], # hardcoded for a particular anatomy slice; also check slice # 37
            lf_ref_resized[:, :, 24], # hardcoded for a particular anatomy slice; also check slice # 37            
            self.LF_ref_im[:, :, 14] # hardcoded for a particular anatomy slice; also check slice # 14
        ]
        for ax, img, title in zip(axs, images, titles):
            ax.imshow(img, cmap='gray')
            ax.set_title(title)
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    import os
    import numpy as np
    import nibabel as nib
    import matplotlib.pyplot as plt

    def visualize_central_slices_mod(self, subject=1, save_png=True, save_dir="preproc_outputs"):
        """
        Visualize central slices and save 3D volumes for each preprocessing iteration.

        Args:
            iteration (int): Iteration number (e.g., 1, 2, 3...) for versioning.
            save_png (bool): Whether to save central slice PNGs and volumes.
            save_dir (str): Directory to save outputs.
        """
        titles = [
            'Original HF (hf_og)', 
            'Resized HF (y_train)', 
            'Noisy LF Sim (im_noisy)', 
            'Upsampled LF Sim (x_train)', 
            'Reference LF (LF_ref_im)'
        ]
        volume_names = ['hf_og', 'y_train', 'im_noisy', 'x_train', 'LF_ref_im']
        volumes = [
            self.hf_og,
            self.y_train,
            self.im_noisy,
            self.x_train,
            self.LF_ref_im
        ]

        # Create save folder
        if save_png:
            os.makedirs(save_dir, exist_ok=True)
            iter_dir = os.path.join(save_dir, f"iteration_{subject}")
            os.makedirs(iter_dir, exist_ok=True)
        
        # --- Central slice visualization ---
        fig, axs = plt.subplots(1, 5, figsize=(20, 5))
        for ax, vol, title, name in zip(axs, volumes, titles, volume_names):
            mid_slice = vol[:, :, vol.shape[2] // 2]
            ax.imshow(mid_slice, cmap='gray')
            ax.set_title(title)
            ax.axis('off')

            if save_png:
                slice_path = os.path.join(iter_dir, f"{name}_slice_vol{subject}.png")
                plt.imsave(slice_path, mid_slice, cmap='gray')

        plt.tight_layout()
        plt.show()

        # --- Save full 3D volumes ---
        if save_png:
            for name, vol in zip(volume_names, volumes):
                vol_path = os.path.join(iter_dir, f"{name}_vol{subject}.nii.gz")
                affine = np.eye(4)
                nii = nib.Nifti1Image(vol.astype(np.float32), affine)
                nib.save(nii, vol_path)
                print(f"[Iteration {subject}] Saved: {vol_path}")



    def resize_noisy_sim_to_hf_resolution(self):
        if self.hf_image is None:
            logger.error("HF image not loaded.")
            return
        # Resample back to original HF resolution
        target_shape = self.y_train.shape
        zoom_factors = [t / s for t, s in zip(target_shape, self.im_noisy.shape)]
        self.simulated_lf_image_upsampled = zoom(self.im_noisy, zoom_factors, order=3)  # Using bicubic interpolation
        print(Fore.GREEN + f'Resized simulated LF image back to target HF shape {target_shape} using zoom factors {zoom_factors}' + Style.RESET_ALL)
        # Smoothen the upsampled image to incorporate off-resonance blurring effect seen at low field
        self.simulated_lf_image_upsampled = gaussian_filter(self.simulated_lf_image_upsampled, sigma=1)
        print(Fore.GREEN + 'Applied Gaussian smoothing to the upsampled simulated LF image' + Style.RESET_ALL)
        # Save the simulated LF image as a NIfTI file
        self.x_train = self.simulated_lf_image_upsampled.copy()  # Save the simulated LF image for training
        return self.simulated_lf_image_upsampled

    def save_data_for_training(self, subject, day_idx):
        """
        Save training data (x_train, y_train) for a given subject and day index.
        Also saves NIfTI (.nii.gz) in a separate nifti/ directory (subject-wise only).
        """

        # -----------------------
        # Main subject folder (UNCHANGED)
        # -----------------------
        subject_folder = os.path.join(self.output_folder, subject)
        os.makedirs(subject_folder, exist_ok=True)

        # -----------------------
        # Train/Test folder (UNCHANGED)
        # -----------------------
        train_test_folder = os.path.join(self.output_folder, "train_test")
        os.makedirs(train_test_folder, exist_ok=True)

        # -----------------------
        # Save .npy (UNCHANGED)
        # -----------------------
        data_dict = {
            "x_train": self.x_train,
            "y_train": self.y_train
        }

        np.save(os.path.join(subject_folder, f"{subject}_day{day_idx}_train_data.npy"), data_dict)
        np.save(os.path.join(train_test_folder, f"{subject}_day{day_idx}_train_data.npy"), data_dict)

        # -----------------------
        # NIfTI root (NEW - separate)
        # -----------------------
        nifti_root = os.path.join(self.output_folder, "nifti")
        nifti_subject = os.path.join(nifti_root, subject)

        x_train_folder = os.path.join(nifti_subject, "X_train")
        y_train_folder = os.path.join(nifti_subject, "Y_train")

        os.makedirs(x_train_folder, exist_ok=True)
        os.makedirs(y_train_folder, exist_ok=True)


        # -----------------------
        # NIfTI saving function
        # -----------------------
        def save_nifti(volume, save_path):
            affine = np.eye(4)  # ⚠️ Replace with real affine if available
            nifti_img = nib.Nifti1Image(volume.astype(np.float32), affine)
            nib.save(nifti_img, save_path)

        # -----------------------
        # Save NIfTI (ONLY subject-wise)
        # -----------------------
        x = self.x_train
        y = self.y_train

        x_name = f"{subject}_day{day_idx}_x.nii.gz"
        y_name = f"{subject}_day{day_idx}_y.nii.gz"

        save_nifti(x, os.path.join(x_train_folder, x_name))
        save_nifti(y, os.path.join(y_train_folder, y_name))

        # -----------------------
        # Logs
        # -----------------------
        print(f"[INFO] NPY saved in:\n  - {subject_folder}\n  - {train_test_folder}")
        print(f"[INFO] NIfTI saved in:\n  - {nifti_subject}")

        return self.hf_og, self.x_train, self.y_train
    
#Read HF data from the selected folder
hf_path = 'Data/data_sim_check/datad4/3T_59228d4'  # Replace with your HF DICOM series folder
output_folder_path = 'niv_raw_data/data_sim_check/'
lf_noise_path = 'stored'  # Replace with your LF .3d file or folder - with repeated noise acquisitions
lf_reference_path = 'niv_raw_data/data_sim_check/59228_D_43/3DTSE/9'  # Replace with your LF reference image path if available - to get target SNR

output_folder = output_folder_path + '59228_D43_9'

print(Fore.MAGENTA + f'LF Simulation Output Folder: {output_folder}' + Style.RESET_ALL)
# Define the path to the IRF_3T folder (High Field Data)
nhp_base_path = 'niv_raw_data/71E-2_All_MR_Not_Anonymized'

subjects = os.listdir(nhp_base_path)
subjects = sorted(subjects)
print(f"Available subjects: {subjects}")

# Subjects to discard
# discard_subjects = ["59081", "59175", "59877"]
# discard_subjects = ['26184', '30366', '34507', '35547', '35528', '59228','59233']
subjects = ['26184', '30366', '34507', '35547', '35528', '59228', '59233', '59877', '59081', '59175']

# Filter subjects
# subjects = [s for s in subjects if s not in discard_subjects]

subjects = ['59175']
s = 0
for subject in subjects:
    folder_path = f'{nhp_base_path}/{subject}' #truct the full path to the DICOM folder
    s+=1
    print(f"\033[92mScanning: {folder_path}\033[0m")

    # Locate folders with T2w images
    day_folders = [d for d in os.listdir(folder_path)
                    if os.path.isdir(os.path.join(folder_path, d)) and "T2_n100" in d]
    day_folders.sort()

    if len(day_folders) < 5:
        print(f" Only found {len(day_folders)} timepoints (expected 5).")

    for day_idx, day_folder in enumerate(day_folders[:5], start=1):
        full_day_path = os.path.join(folder_path, day_folder)
        print(f" Reading Day {day_idx} from: {full_day_path}")
        # if day_idx == 5:
        hf_path = full_day_path
        print(Fore.MAGENTA + f'Processing Subject: {subject}, Day: {day_idx} {full_day_path}' + Style.RESET_ALL)
        Halbach_sim_worker = LF_sim_worker(hf_path, lf_noise_path, lf_reference_path, target_resolution=[1, 1, 2], output_folder=output_folder)
        Halbach_sim_worker.load_data()
        Halbach_sim_worker.resize_hf_to_target_resolution()
        Halbach_sim_worker.compute_noise(visualization=False)
        Halbach_sim_worker.add_noise_to_hf_image(alpha = 0.5, max_iterations=800, snr_tolerance=0.5, visualization=False)
        Halbach_sim_worker.resize_noisy_sim_to_hf_resolution() # resample back to target resolution specified - usually 1 x 1 x 2 mm_cubed for NiV
        [hf_og, x_train, y_train] = Halbach_sim_worker.save_data_for_training(subject=subject, day_idx=day_idx)  # saves the x_train and y_train as .npy files in the output folder
        print(Fore.GREEN + f'Saved training data in {Halbach_sim_worker.output_folder}' + Style.RESET_ALL)
        print(Fore.CYAN + f'Original HF image shape: {hf_og.shape}, Simulated LF image shape: {x_train.shape}, Resized HF image shape: {y_train.shape}, Target resolution: {Halbach_sim_worker.target_resolution}' + Style.RESET_ALL)
        Halbach_sim_worker.visualize_central_slices_mod(subject=s, save_png=True, save_dir="preproc_outputs")
        # Halbach_sim_worker.visualize_central_slices()