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
import sys
sys.path.insert(0, './data_read_code')
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import os
import random   
from skimage.util import view_as_windows
from skimage import exposure
from scipy.stats import norm
import warnings
import keaDataProcessing as keaProc
from utils_sim import *
import os
from read_kea3d import kea3d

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
        initial_snr, _, _, _, _ = estimate_image_snr(self.hf_image)
        print(Fore.CYAN + f'Initial HF Image SNR: {initial_snr:.2f}' + Style.RESET_ALL)

        lf_sim_target_snr, _, _, _, _ = estimate_image_snr(self.LF_ref_im)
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
            current_snr, _, _, _, _ = estimate_image_snr(im_noisy)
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
    
    # def visualize_central_slices(self):
    #     fig, axs = plt.subplots(1, 5, figsize=(20, 5))
    #     titles = ['Original HF (hf_og)', 'Resized HF (y_train)', 'Noisy LF Sim (im_noisy)', 'Upsampled LF Sim (x_train)', 'Reference LF (LF_ref_im)']
    #     # images = [
    #     #     self.hf_og[:, :, self.hf_og.shape[2] // 2],
    #     #     self.y_train[:, :, self.y_train.shape[2] // 2],
    #     #     self.im_noisy[:, :, self.im_noisy.shape[2] // 2],
    #     #     self.x_train[:, :, self.x_train.shape[2] // 2],
    #     #     self.LF_ref_im[:, :, self.LF_ref_im.shape[2] // 2]
    #     # ]

    #     images = [
    #         self.hf_og[:, :, 13], # hardcoded for a particular anatomy slice; also check slice # 40
    #         self.y_train[:, :, 5], # hardcoded for a particular anatomy slice; also check slice # 14
    #         self.im_noisy[:, :, 2], # hardcoded for a particular anatomy slice; also check slice # 5
    #         self.x_train[:, :, 13], # hardcoded for a particular anatomy slice; also check slice # 37
    #         self.LF_ref_im[:, :, 6] # hardcoded for a particular anatomy slice; also check slice # 14
    #     ]
    #     for ax, img, title in zip(axs, images, titles):
    #         ax.imshow(img, cmap='gray')
    #         ax.set_title(title)
    #         ax.axis('off')
    #     plt.tight_layout()
    #     plt.show()

    def visualize_central_slices(self):

        fig, axs = plt.subplots(1, 5, figsize=(20, 5))

        titles = [
            'Original HF (hf_og)',
            'Resampled HF (y_train)',
            'Noisy LF Sim (im_noisy)',
            'Upsampled LF Sim (x_train)',
            'Reference LF (LF_ref_im)'
        ]

        # ---------------------------------------------------------
        # Automatically select central slice for each volume
        # ---------------------------------------------------------
        hf_og_slice = self.hf_og.shape[2] // 2
        y_train_slice = self.y_train.shape[2] // 2
        im_noisy_slice = self.im_noisy.shape[2] // 2
        x_train_slice = self.x_train.shape[2] // 2
        lf_ref_slice = self.LF_ref_im.shape[2] // 2

        images = [
            self.hf_og[:, :, hf_og_slice],
            self.y_train[:, :, y_train_slice],
            self.im_noisy[:, :, im_noisy_slice],
            self.x_train[:, :, x_train_slice],
            self.LF_ref_im[:, :, lf_ref_slice]
        ]

        # ---------------------------------------------------------
        # Display
        # ---------------------------------------------------------
        for ax, img, title in zip(axs, images, titles):

            ax.imshow(img, cmap='gray')
            ax.set_title(title)
            ax.axis('off')

        plt.tight_layout()
        plt.show()
        plt.close()

    def resize_noisy_sim_to_hf_resolution(self):
        if self.hf_image is None:
            logger.error("HF image not loaded.")
            return
        # Resample back to original HF resolution

        target_shape = self.y_train.shape
        print(Fore.CYAN + f'Resizing simulated LF image from shape {self.im_noisy.shape} to target HF shape {target_shape}' + Style.RESET_ALL)
        zoom_factors = [t / s for t, s in zip(target_shape, self.im_noisy.shape)]
        self.simulated_lf_image_upsampled = zoom(self.im_noisy, zoom_factors, order=3)  # Using bicubic interpolation
        print(Fore.GREEN + f'Resized simulated LF image back to target HF shape {target_shape} using zoom factors {zoom_factors}' + Style.RESET_ALL)
        
        # Save the simulated LF image as a NIfTI file
        self.x_train = self.simulated_lf_image_upsampled.copy()  # Save the simulated LF image for training
        return self.simulated_lf_image_upsampled

    # def save_data_for_training(self):
    #     if not os.path.exists(self.output_folder):
    #         os.makedirs(self.output_folder)
    #     # Save x_train and y_train as .npy files
    #     # Combine x_train and y_train into a dictionary and save as a single .npy file
    #     data_dict = {'x_train': self.x_train, 'y_train': self.y_train}
    #     np.save(os.path.join(self.output_folder, 'train_data.npy'), data_dict)
    #     return self.hf_og, self.x_train, self.y_train
    

    def save_data_for_training(self):

        if self.output_folder is None:
            raise ValueError("output_folder is not specified.")

        # ---------------------------------------------------------
        # Get a meaningful name from the input HF path
        # ---------------------------------------------------------
        input_name = os.path.basename(
            os.path.normpath(self.hf_path)
        )

        # Remove extensions if present
        input_name = input_name.replace(".nii.gz", "")
        input_name = input_name.replace(".nii", "")
        input_name = input_name.replace(".dcm", "")

        # ---------------------------------------------------------
        # Create subject/input-specific folder
        # ---------------------------------------------------------
        subject_output_folder = os.path.join(
            self.output_folder,
            input_name
        )

        os.makedirs(
            subject_output_folder,
            exist_ok=True
        )

        # ---------------------------------------------------------
        # Get target resolution and add it to filename
        # Example:
        # [1, 1, 2] -> 1x1x2mm
        # [1.5, 1.5, 2] -> 1.5x1.5x2mm
        # ---------------------------------------------------------
        resolution_name = "x".join(
            str(int(r)) if float(r).is_integer() else str(r)
            for r in self.target_resolution
        )

        resolution_name = f"{resolution_name}mm"

        # ---------------------------------------------------------
        # Save filename
        # ---------------------------------------------------------
        output_name = f"{input_name}_LFsim_{resolution_name}.npy"

        print(Fore.CYAN +
            f"\nSaving LF simulation data for {input_name} at "
            f"target resolution {self.target_resolution} mm" +
            Style.RESET_ALL
        )

        output_path = os.path.join(
            subject_output_folder,
            output_name
        )

        # ---------------------------------------------------------
        # Four images corresponding to first four visualization
        # columns
        # ---------------------------------------------------------
        data_dict = {
            "hf_original": self.hf_og,
            "hf_resampled": self.y_train,
            "lf_simulated": self.im_noisy,
            "lf_simulated_upsample"
            "d": self.x_train
        }

        # ---------------------------------------------------------
        # Check all arrays
        # ---------------------------------------------------------
        for name, array in data_dict.items():

            if array is None:
                raise ValueError(
                    f"{name} is None. "
                    "Run the complete simulation pipeline first."
                )

        # ---------------------------------------------------------
        # Save
        # ---------------------------------------------------------
        np.save(
            output_path,
            data_dict,
            allow_pickle=True
        )

        print(
            Fore.GREEN +
            f"\nSaved LF simulation data:\n{output_path}" +
            Style.RESET_ALL
        )

        print("\nSaved arrays:")

        for name, array in data_dict.items():

            print(
                f"  {name:25s} "
                f"shape = {array.shape}"
            )

        return self.hf_og, self.x_train, self.y_train

# Read HF data from the selected folder
hf_path = 'niv_raw_data/Nipah_IRF_data/Retro_data/Only T2/AGM_08671/2018-08__Studies/AFRICAN.GREEN^NA_08671_MR_2018-08-08_071717_MR.BRAIN.WOWCONTRAST_T2W.TSE_n30__00000'  # Replace with your HF DICOM series folder
lf_noise_path = 'stored'  # Replace with your LF .3d file or folder - with repeated noise acquisitions
lf_reference_path = 'niv_raw_data/LFMRI_DATA_IRF/IRF_071E_2_C1_20240920/59228_D_43/3DTSE/9'  # Replace with your LF reference image path if available - to get target SNR
output_folder = 'niv_raw_data/Nipah_IRF_data/Retro_data/t2_sim_300/'

target_resolutions = [
    [1.0, 1.0, 2.0],
    [2.0, 2.0, 2.0],
    [1.5, 1.5, 2.0],
    [1.0, 1.0, 3.0],
    [1.0, 1.0, 5.0],
    [2.0, 2.0, 5.0],
    [1.0, 1.0, 4.0]
]

for target_resolution in target_resolutions:

    print("\n" + "=" * 80)
    print(
        Fore.CYAN +
        f"Running LF simulation at target resolution: "
        f"{target_resolution} mm" +
        Style.RESET_ALL
    )
    print("=" * 80)

    # ---------------------------------------------------------
    # Create worker for this resolution
    # ---------------------------------------------------------
    Halbach_sim_worker = LF_sim_worker(
        hf_path,
        lf_noise_path,
        lf_reference_path,
        target_resolution=target_resolution,
        output_folder=output_folder
    )

    # ---------------------------------------------------------
    # Load data
    # ---------------------------------------------------------
    Halbach_sim_worker.load_data()

    # ---------------------------------------------------------
    # Resample HF to target resolution
    # ---------------------------------------------------------
    Halbach_sim_worker.resize_hf_to_target_resolution()

    # ---------------------------------------------------------
    # Compute LF noise
    # ---------------------------------------------------------
    Halbach_sim_worker.compute_noise(
        visualization=False
    )

    # ---------------------------------------------------------
    # Add noise to simulate LF
    # ---------------------------------------------------------
    Halbach_sim_worker.add_noise_to_hf_image(
        alpha=0.5,
        max_iterations=200,
        snr_tolerance=0.10,
        visualization=False
    )
    
    # ---------------------------------------------------------
    # Upsample simulated LF back to target resolution
    # ---------------------------------------------------------
    Halbach_sim_worker.resize_noisy_sim_to_hf_resolution()

    # ---------------------------------------------------------
    # Save data
    # ---------------------------------------------------------
    hf_og, x_train, y_train = \
        Halbach_sim_worker.save_data_for_training()

    # ---------------------------------------------------------
    # Print results
    # ---------------------------------------------------------
    print(
        Fore.GREEN +
        f"Saved training data in "
        f"{Halbach_sim_worker.output_folder}" +
        Style.RESET_ALL
    )

    print(
        Fore.CYAN +
        f"Original HF image shape: {hf_og.shape}, "
        f"Simulated LF image shape: {x_train.shape}, "
        f"Resized HF image shape: {y_train.shape}, "
        f"Target resolution: {Halbach_sim_worker.target_resolution}" +
        Style.RESET_ALL
    )

    # ---------------------------------------------------------
    # Visualization
    # ---------------------------------------------------------
    # Halbach_sim_worker.visualize_central_slices()

    print(
        Fore.GREEN +
        f"Completed resolution: {target_resolution}" +
        Style.RESET_ALL
    )

# Halbach_sim_worker = LF_sim_worker(hf_path, lf_noise_path, lf_reference_path, target_resolution=[2.0, 2.0, 2], output_folder=output_folder)
# Halbach_sim_worker.load_data()
# Halbach_sim_worker.resize_hf_to_target_resolution()
# Halbach_sim_worker.compute_noise(visualization=False)

# Halbach_sim_worker.add_noise_to_hf_image(alpha = 0.5, max_iterations=150, snr_tolerance=0.10, visualization=False)
# Halbach_sim_worker.resize_noisy_sim_to_hf_resolution() # resample back to target resolution specified - usually 1 x 1 x 2 mm_cubed for NiV
# [hf_og, x_train, y_train] = Halbach_sim_worker.save_data_for_training()  # saves the x_train and y_train as .npy files in the output folder
# print(Fore.GREEN + f'Saved training data in {Halbach_sim_worker.output_folder}' + Style.RESET_ALL)
# print(Fore.CYAN + f'Original HF image shape: {hf_og.shape}, Simulated LF image shape: {x_train.shape}, Resized HF image shape: {y_train.shape}, Target resolution: {Halbach_sim_worker.target_resolution}' + Style.RESET_ALL)
# Halbach_sim_worker.visualize_central_slices()