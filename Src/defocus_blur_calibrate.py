#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate defocus-blur functions with focus distances and depths

@author: Bo-Hsun Chen
"""

import argparse
import numpy as np
import glob
import os
import rawpy
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import scipy
import importlib.util
import sys
import torch
from math import pi
import json

#############################
#### Function set starts ####
#############################

def ShiftArray(arr: np.ndarray, shift: int) -> np.ndarray:
    """
    Shift a 1D array by a specified number of positions, filling the vacated positions with NaN.

    Parameters
    ----------
    arr: np.ndarray
        1D numpy array to be shifted
    
    shift: int
        Integer number of positions to shift the array. Positive values shift to the right, negative values shift to the left.

    Returns
    -------
    result: np.ndarray
        1D numpy array of the same length as arr, with values shifted and vacated positions filled with NaN.
    """

    n = len(arr)
    result = np.full(n, np.nan, dtype=float)
    
    if shift > 0:
        result[shift:] = arr[:-shift]
    
    elif shift < 0:
        result[:shift] = arr[-shift:]
    
    else:
        result = arr
    
    return result


def FastDFT(signal_intensity: np.ndarray, pixel_locations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform a fast discrete Fourier transform on a signal with non-uniform sampling rate.

    Parameters
    ----------
    signal_intensity: np.ndarray
        1D numpy array of relative pixel intensity

    pixel_locations: np.ndarray
        1D numpy array of pixel locations in millimeters

    Returns
    -------
    magnitude: np.ndarray
        1D numpy array of the magnitude of the Fourier transform
    
    frequency: np.ndarray
        1D numpy array of the frequency values in cycles per millimeter
    """

    # Ensure input arrays are numpy arrays
    signal_intensity = np.array(signal_intensity)
    pixel_locations = np.array(pixel_locations)
    
    # Check if input arrays have the same length
    if signal_intensity.shape != pixel_locations.shape:
        raise ValueError("Input arrays must have the same length")
    
    # Compute the DFT using numpy's FFT function
    fft_result = np.fft.fft(signal_intensity)
    
    # Compute the corresponding frequencies
    num_points = len(signal_intensity)
    sample_spacing = np.mean(np.diff(pixel_locations))
    frequency = np.fft.fftfreq(num_points, d=sample_spacing)
    
    # Compute the magnitude of the FFT result
    magnitude = np.abs(fft_result)
    
    # Sort the frequency and magnitude arrays to ensure symmetry around x=0
    indices = np.argsort(frequency)
    frequency = frequency[indices]
    magnitude = magnitude[indices]
    
    # Return the magnitude and frequency arrays
    return magnitude, frequency


def ReadDepthFromFile(file_path: str) -> np.ndarray:
    """
    Read depth map from a binary file with a specific format.

    Prameters
    ---------
    file_path: str
        String path to the binary file containing the depth map.

    Returns
    -------
    depth_map: np.ndarray
        2D numpy array of shape (height, width) containing the depth values in meters.
    """
    
    with open(file_path, 'rb') as file:
        # Read width, height, number of channels, and bit depth (each as uint16)
        width = int.from_bytes(file.read(2), byteorder='little')
        height = int.from_bytes(file.read(2), byteorder='little')
        num_chs = int.from_bytes(file.read(2), byteorder='little')
        bit_depth = int.from_bytes(file.read(2), byteorder='little')
        
        if (num_chs != 1):
            raise ValueError(f"Expected 1 channel, but got {num_chs}")
        
        # Calculate the total number of pixels
        total_pixels = width * height * num_chs
        
        # Read the map data
        depth_map = np.frombuffer(file.read(total_pixels * 4), dtype=np.float32)
        
        # Reshape the data to match the image dimensions
        depth_map = depth_map.reshape((height, width))
        
        return depth_map

###########################
#### Function set ends ####
###########################

#########################
#### Parse arguments ####
#########################
parser = argparse.ArgumentParser(description='defocus_blur_calibrate')
parser.add_argument('--kernel_type', required=True, type=str, default=None, help='type of kernel in the defocus-blur layer, gaussian or uniform')
parser.add_argument('--viz_steps', action='store_true', help='visualize step responses')
parser.add_argument('--save_output', action='store_true')

args = parser.parse_args()
kernel_type = args.kernel_type # ["gaussian", "uniform"]
viz_steps = args.viz_steps
save_output = args.save_output

# kernel_type = "gaussian"
# viz_steps = False
# save_output = False


####################
#### Parameters ####
####################
#### Paths
real_photo_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/DEFOCUS_PNG/"
synth_img_dir  = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Synth/DEFOCUS_PNG/"
phys_cam_model_path = "../../DiffPhysCam-NovelViewSynthesis/models/cam_model.py"
phys_cam_model_params_path = f"../phys_cam_model_params_defocus_{kernel_type}.json" # phys_cam model parameters path
out_img_dir = f"../../DiffPhysCam_Data/CameraCalibrateExp_Output/DEFOCUS_{kernel_type.upper()}_OUTPUT_PNG/"
# synth_img_dir = "../Data/Synth/DEFOCUS_PNG/Round3/"

# focus_dists = [150, 300, 600, 1000, 1500, 2000] # [mm]
# depths = [150, 300, 600, 1000, 1500, 2000] # [mm]
focus_dists  = [150, 300, 600, 1000, 2000] # [mm]
depths       = [150, 300, 600, 1000, 2000] # [mm]
actual_dists = [162, 312, 612,  998, 2023] # [mm]
# end_pnts_list = [[-35, 35], [-20, 20], [-10, 10], [-7.5,7.5], [-6, 6], [-5, 5]] # [mm]
end_pnts_list = [[-35, 35], [-15, 15], [-7.5, 7.5], [-6, 6], [-5, 5]] # [mm]
card_w = 225 # [mm]
fig_dpi = 200
fig_font_size = 16
device ="cuda"
shrink_factor = 2
img_h = 1536 // shrink_factor
img_w = 2048 // shrink_factor
depth_map_h = 1536 // 2
depth_map_w = 2048 // 2

focal_length = 0.005 # [m]
pixel_size = 3.45e-6 # [m]
near_clip = 0.01 # [m]
far_clip = 100 # [m]

#### Optimization
if (kernel_type == "gaussian"):
    learning_rate = 1.0
elif (kernel_type == "uniform"):
    learning_rate = 1.0

#### Lens parameters (Arducam LN042 5mm lens)
with open(phys_cam_model_params_path) as json_file:
    cam_params = json.load(json_file)

vignet_gain = cam_params["gain_params"]["vignet_gain"] # [1/1]
hFOV = cam_params['hFOV'] * pi / 180.0 # [rad]
sensor_width = 2 * focal_length * np.tan(hFOV / 2) # [m]

max_CoC = cam_params["gain_params"]["max_CoC"] # [px]

######################
######## MAIN ########
######################

#### Import phys_cam model from DiffPhysCam-NovelViewSynthesis repo ####
spec = importlib.util.spec_from_file_location("phys_cam", phys_cam_model_path)
my_modules = importlib.util.module_from_spec(spec)
sys.modules["module.name"] = my_modules
spec.loader.exec_module(my_modules)

phys_cam = my_modules.PhysDiffCamera(img_h, img_w, 1234, 'cuda')

rgb_QEs = np.array([0., 0., 0.], dtype=float)

gain_params = {
    'defocus_bias': 0.,
    'vignet_gain': vignet_gain,
    'aggregator_gain': 0., # proportional gain of illumination aggregation, [1/1]
    'expsr2dv_gains': [0., 0., 0.],
    'expsr2dv_biases': [0., 0., 0.],
    'expsr2dv_gamma': 0.,
    'expsr2dv_crf_type': 'linear',
    'max_CoC': max_CoC,
}

noise_params = {
    'dark_currents': [0., 0., 0.], # dark currents and hot-pixel noises, [electron/sec]
    'noise_gains': [0., 0., 0.], # temporal noise gains, [1/1]
    'STD_reads': [0., 0., 0.], # STDs of FPN and readout noises, [electron]
    'FPN_rng_seed': 1234, # seed of random number generator for readout and FPN noises
}

box_inside_len = 1.0 # [m]
scene_center = np.array([box_inside_len/2, 0., box_inside_len/2])
nominal_light_center_posi = np.array([0.250, 0.275, box_inside_len])
max_scene_light = 1800 * 0.10 / np.sum((scene_center - nominal_light_center_posi)**2) # [lux = lumen/m^2]

phys_cam.BuildVignetMask(sensor_width, focal_length) 
phys_cam.artifact_switches = {
    "vignetting": True,
    "defocus_blur": True,
    "aggregate": False,
    "add_noise": False,
    "expsr2dv": False,
}

## Initial values of parameters for iterative calibration 
gain_params['defocus_gain'] = 1.0
round_start = 0
num_rounds = 4 

## Debug, after calibration
# gain_params['defocus_gain'] = cam_params["gain_params"]["defocus_gain"]
# round_start = 0
# num_rounds = 2


real_defocus_Ds = np.zeros((len(depths), len(focus_dists)), dtype=float)

## round_idx, 0: real photos; >=1: synthetic images
for round_idx in range(round_start, round_start + num_rounds):

    phys_cam.SetModelParameters(sensor_width, pixel_size, max_scene_light, rgb_QEs, gain_params, noise_params)
    
    synth_defocus_Ds = np.zeros((len(depths), len(focus_dists)), dtype=float)
    
    #### Calibrate pixel to actual length mapping
    
    ## Real
    if (round_idx == 0):
        pntAs = [[0, 0], [320, 927], [703, 827], [828, 805], [938, 762]] # [px]
        pntBs = [[np.inf, np.inf], [1732, 940], [1365, 828], [1212, 808], [1123, 763]] # [px]
    
    ## Synth
    else:
        ROI_x = [[10, 2038], [433, 1610], [725, 1320], [863, 1203], [948, 1110]] # [px]
        ROI_y = [[10, 1526], [10, 1526], [368, 1165], [525, 1010], [652, 884]] # [px]
        pntAs = [[0, 0], [427, 0], [719, 0], [837, 0], [934, 0]] # [px]
        pntBs = [[np.inf, np.inf], [1616, 0], [1326, 0], [1209, 0], [1116, 0]] # [px]
        
    px_to_lengths = np.linalg.norm(np.array(pntBs) - np.array(pntAs), ord=2, axis=1)
    px_to_lengths = card_w / px_to_lengths # [mm/px]
    
    ## get the value for d = 150 mm by linear extrapolation: y = a * x + b
    #plt.plot(depths[1:], px_to_lengths[1:]) # debug
    a, b, r_value, _, _ = scipy.stats.linregress(depths[1:], px_to_lengths[1:])
    # print(f'linear regress. R^2: {r_value**2:.4f}')
    px_to_lengths[0] = a * depths[0] + b
    del a, b, r_value
    
    #### Calibrate defocus blur ####
    for focus_dist_idx in range(len(focus_dists)):
    # for focus_dist_idx in [0]: # debug
        
        focus_dist = focus_dists[focus_dist_idx]
        # print(f"{cond} defocus diameters of U = {focus_dist} mm: [mm]")
        if (viz_steps and (round_idx == 0 or round_idx == round_start + num_rounds - 1)):
            plt.figure(dpi=fig_dpi)
        
        for depth_idx in range(len(depths)):
        # for depth_idx in [2]: # debug
            
            depth = depths[depth_idx]
            print(f"Round {round_idx} / {num_rounds - 1}: focus_dist = {focus_dist:04d} mm , depth = {depth:04d} mm")
            
            ## Read and convert image to GRAY image
            # Real
            if (round_idx == 0):
                img_name = f"U_{focus_dist:04d}_d_{depth:04d}_crop.png"
                img = cv2.imread(real_photo_dir + img_name, cv2.IMREAD_UNCHANGED)
                assert (img is not None), f"cannot read {real_photo_dir + img_name}"
                img = img.astype(np.float32) / np.iinfo(img.dtype).max
                
            ## Synth
            else:
                img_name = f"radiance_d_{depth:04d}.png"
                depth_map_name = f"depth_d_{depth:04d}.bin"
                
                ## read synthetic radiance and depth map
                radiance = cv2.imread(synth_img_dir + img_name, cv2.IMREAD_UNCHANGED)
                assert (radiance is not None), f"cannot read {synth_img_dir + img_name}"
                radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
                radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
                if (img_h < radiance.shape[0]):
                    radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                
                depth_map = ReadDepthFromFile(synth_img_dir + depth_map_name) # [m]
                depth_map = cv2.flip(depth_map, 0)
                depth_map[depth_map < near_clip] = 0.
                depth_map[depth_map > far_clip] = 0.
                if (depth_map_h < depth_map.shape[0]):
                    depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
                
                
                # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
                cam_config = {
                    "aperture_num": 1.6,
                    "expsr_time": 0.089472,
                    "ISO": 100,
                    "focal_length": 0.005,
                    "focus_dist": focus_dist / 1000.0, # [m]
                }
                cam_ctrl_params = [
                    cam_config["aperture_num"], cam_config["expsr_time"],
                    cam_config["ISO"], cam_config["focal_length"],
                    cam_config["focus_dist"]
                ]
                
                sparse_tensor, defocus_D_map = phys_cam.GetSparseTensor(
                    depth_map,
                    cam_config,
                    kernel_type,
                    remove_bound=False,
                )
                with torch.no_grad():
                    img = phys_cam(
                        torch.tensor(radiance).unsqueeze(0).to(device),
                        [sparse_tensor],
                        torch.tensor([cam_ctrl_params], dtype=torch.float32),
                        depth_map_h, depth_map_w,
                    )[0].cpu().numpy()
                
                del sparse_tensor, defocus_D_map, radiance, depth_map
                torch.cuda.empty_cache()

                # if (img_h < radiance.shape[0]):
                #     img = cv2.resize(img, (radiance.shape[1], radiance.shape[0]), interpolation=cv2.INTER_LINEAR)
            
            # Real
            if (round_idx == 0):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if (shrink_factor > 1):
                    img = cv2.resize(img, (img.shape[1] // shrink_factor, img.shape[0] // shrink_factor), interpolation=cv2.INTER_NEAREST)
            
            ## Synth
            else:
                img = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
                img = img[ROI_y[depth_idx][0] // shrink_factor: ROI_y[depth_idx][1] // shrink_factor,
                          ROI_x[depth_idx][0] // shrink_factor: ROI_x[depth_idx][1] // shrink_factor]
                img = cv2.flip(cv2.flip(img, 0), 1)

                if (save_output and round_idx == round_start + num_rounds - 1):
                    save_img_name = f"U_{focus_dist:04d}_d_{depth:04d}"
                    save_img_path = os.path.join(out_img_dir, f"{kernel_type}_{save_img_name}.png")
                    photo_size = cv2.imread(real_photo_dir + save_img_name + "_crop.png", cv2.IMREAD_UNCHANGED).shape[:2]
                    save_img = cv2.resize(img, (photo_size[1], photo_size[0]), interpolation=cv2.INTER_LINEAR)
                    save_img = (save_img * 65535.0).astype(np.uint16)
                    assert(cv2.imwrite(save_img_path, save_img)), f"Cannot save {save_img_path} ..."

            ROI_h, ROI_w = img.shape
            for row_idx in range(ROI_h):
            # for row_idx in [1530]: # debug
                
                ## Normalize x-axis and y-axis to 0 to 1
                x_coord = np.arange(ROI_w, dtype=float) * px_to_lengths[depth_idx] * shrink_factor
                y_coord = img[row_idx, :]
                y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
                
                ## Align plots to the point around y = 0.5 to x = 0.5
                middle_idx = ROI_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
                shift = ROI_w // 2 - middle_idx
                y_coord = ShiftArray(y_coord, shift)
                img[row_idx, :] = y_coord
                
                # plt.plot(x_coord, y_coord) # check
            
            y_coord = np.nanmean(img, axis=0)
            
            middle_idx = ROI_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
            x_coord -= x_coord[middle_idx]
            
            # shift = ROI_w // 2 - middle_idx
            # y_coord = ShiftArray(y_coord, shift)
            # y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
            
            ## cut signals outside of x-range
            x_min_idx = np.argmax(x_coord > end_pnts_list[focus_dist_idx][0]) - 1
            x_max_idx = np.argmin(x_coord < end_pnts_list[focus_dist_idx][1])
            y_coord = y_coord[x_min_idx : x_max_idx + 1]
            x_coord = x_coord[x_min_idx : x_max_idx + 1]
            
            ## normalize y-axis to 0 to 1 again
            y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
            
            ## Find 90% and 10% positions in [mm]
            y_90_idx = np.argmax(y_coord <= 0.9)
            # print(f"{y_coord[y_90_idx]:.4f} , {y_coord[y_90_idx + 1]:.4f}")
            x_90 = np.interp(0.9, y_coord[y_90_idx-1 : y_90_idx+1], x_coord[y_90_idx-1 : y_90_idx+1]) # [mm]
            
            y_10_idx = np.argmax(y_coord <= 0.1)
            # print(f"{y_coord[y_10_idx-1]:.4f} , {y_coord[y_10_idx]:.4f}")
            x_10 = np.interp(0.1, y_coord[y_10_idx-1 : y_10_idx+1], x_coord[y_10_idx-1 : y_10_idx+1]) # [mm]
            
            # print(f'{(x_10 - x_90):.4f}')
            
            ## Real
            if (round_idx == 0):
                # real_defocus_Ds[depth_idx, focus_dist_idx] = (x_10 - x_90) / px_to_lengths[depth_idx]
                real_defocus_Ds[depth_idx, focus_dist_idx] = (x_10 - x_90)
            
            ## Synth
            else:
                # synth_defocus_Ds[depth_idx, focus_dist_idx] = (x_10 - x_90) / px_to_lengths[depth_idx]
                synth_defocus_Ds[depth_idx, focus_dist_idx] = (x_10 - x_90)
            
            if (viz_steps and (round_idx == 0 or round_idx == round_start + num_rounds - 1)):
                # plt.scatter(x_coord, y_coord,s=10)        
                plt.plot(x_coord, y_coord, label=f"d={actual_dists[depth_idx]} mm")
            
            # Y, X = FastDFT(y_coord, x_coord)
            # Y = (Y - np.min(Y)) / (np.max(Y) - np.min(Y))
            # plt.plot(X, Y, label=f"d={depth} mm")
            
        
        #### viz ####
        if (viz_steps and (round_idx == 0 or round_idx == round_start + num_rounds - 1)):
            plt.xlim(end_pnts_list[focus_dist_idx])
            # plt.xlim([-6, 6])
            plt.title(f'{("Real" if (round_idx == 0) else "Synth")}, U = {actual_dists[focus_dist_idx]} mm', fontsize=fig_font_size)
            
            plt.xlabel('aligned pixel position [mm]', fontsize=fig_font_size)
            plt.ylabel('relative intensity', fontsize=fig_font_size)
            plt.yticks(fontsize=fig_font_size)
            plt.xticks(fontsize=fig_font_size)
            
            # plt.xlabel('spacial frequency [cycle/mm]')
            # plt.ylabel('magnitude')
            
            plt.legend(fontsize=fig_font_size-2)
            plt.show(block=False)
    
    # real_defocus_Ds = np.array([
    #     [0.245742, 0.860095, 1.22871, 1.22871, 1.47445],
    #     [1.9121, 0.637367, 0.95605, 0.95605, 0.95605],
    #     [8.83685, 3.39879, 1.35952, 1.35952, 1.35952],
    #     [15.2339, 5.8592, 2.34368, 2.34368, 2.34368],
    #     [31.6212, 14.5944, 4.86479, 4.86479, 4.86479],
    # ], dtype=float)
    # assert False
    
    if (round_idx == 0):
        print("\nReal, Dropping length (mm)")
        for depth_idx in range(real_defocus_Ds.shape[0]):
            for focus_dist_idx in range(real_defocus_Ds.shape[1]):
                print(f"{real_defocus_Ds[depth_idx, focus_dist_idx]: .3f}", end="\t")
            
            print()
        
        print()

        real_defocus_Ds = real_defocus_Ds[~np.eye(real_defocus_Ds.shape[0], dtype=bool)].reshape(-1)
        
    else:
        print("\nSynth, Dropping length (mm)")
        for depth_idx in range(synth_defocus_Ds.shape[0]):
            for focus_dist_idx in range(synth_defocus_Ds.shape[1]):
                print(f"{synth_defocus_Ds[depth_idx, focus_dist_idx]: .3f}", end="\t")
            
            print()
        print()

        ## Calculate mean error rate and defocus gain scale factor
        if (round_start == 0):
            synth_defocus_Ds = synth_defocus_Ds[~np.eye(synth_defocus_Ds.shape[0], dtype=bool)].reshape(-1)
            mean_err_rate = np.mean(np.abs(synth_defocus_Ds - real_defocus_Ds) / real_defocus_Ds)
            print(f"Round {round_idx}, kernel type: {kernel_type}, defocus_gain: {gain_params['defocus_gain']:.6f}")
            print(f"mean error rate: {(mean_err_rate * 100.0): .6f} %")
            print()
            ratios = np.divide(real_defocus_Ds, synth_defocus_Ds, out=np.full_like(real_defocus_Ds, np.inf), where=(synth_defocus_Ds != 0))
            defocus_gain_scale = np.mean(ratios[np.isfinite(ratios)])
            gain_params['defocus_gain'] *= (defocus_gain_scale * learning_rate)

plt.show(block=True)

####### old version ########
"""
for cond in ["synth", "real"]:
# for cond in ["synth"]: # debug

    img_dir = img_dir_dict[cond]
    
    #### calibrate pixel to actual length mapping
    if (cond == "real"):
        # pntAs = [[0, 0], [320, 927], [703, 827], [828, 805], [904, 768], [938, 762]] # [px]
        # pntBs = [[np.inf, np.inf], [1732, 940], [1365, 828], [1212, 808], [1157, 772], [1123, 763]] # [px]
        pntAs = [[0, 0], [320, 927], [703, 827], [828, 805], [938, 762]] # [px]
        pntBs = [[np.inf, np.inf], [1732, 940], [1365, 828], [1212, 808], [1123, 763]] # [px]
    
    elif (cond == "synth"):
        # ROI_x = [[10, 2038], [433, 1610], [725, 1320], [863, 1203], [916, 1142], [948, 1110]] # [px]
        # ROI_y = [[10, 1526], [10, 1526], [368, 1165], [525, 1010], [608, 927], [652, 884]] # [px]
        # pntAs = [[0, 0], [427, 0], [719, 0], [837, 0], [900, 0], [934, 0]] # [px]
        # pntBs = [[np.inf, np.inf], [1616, 0], [1326, 0], [1209, 0], [1148, 0], [1116, 0]] # [px]
        ROI_x = [[10, 2038], [433, 1610], [725, 1320], [863, 1203], [948, 1110]] # [px]
        ROI_y = [[10, 1526], [10, 1526], [368, 1165], [525, 1010], [652, 884]] # [px]
        pntAs = [[0, 0], [427, 0], [719, 0], [837, 0], [934, 0]] # [px]
        pntBs = [[np.inf, np.inf], [1616, 0], [1326, 0], [1209, 0], [1116, 0]] # [px]
        
        
    px_to_lengths = np.linalg.norm(np.array(pntBs) - np.array(pntAs), ord=2, axis=1)
    px_to_lengths = card_w / px_to_lengths # [mm/px]
    
    ## get the value for d = 150 mm by linear extrapolation: y = a * x + b
    #plt.plot(depths[1:], px_to_lengths[1:]) # check
    a, b, r_value, _, _ = scipy.stats.linregress(depths[1:], px_to_lengths[1:])
    # print(f'linear regress. R^2: {r_value**2:.4f}')
    px_to_lengths[0] = a * depths[0] + b
    del a, b, r_value
    
    #### calibrate defocus blur
    for focus_dist_idx in range(len(focus_dists)):
    # for focus_dist_idx in [0]: # test
        
        focus_dist = focus_dists[focus_dist_idx]
        # print(f"{cond} defocus diameters of U = {focus_dist} mm: [mm]")
        if (viz):
            plt.figure(dpi=fig_dpi)
        
        for depth_idx in range(len(depths)):
        # for depth_idx in [3]: # test
            
            depth = depths[depth_idx]
            
            # read and convert image to GRAY image
            if (cond == "real"):
                img_name = "U_" + str(focus_dist).zfill(4) + "_d_" + str(depth).zfill(4) + "_crop.png"
            
            elif (cond == "synth"):
                img_name = "U_" + str(focus_dist).zfill(4) + "_d_" + str(depth).zfill(4) + ".png"
            
            img = cv2.imread(img_dir + img_name, cv2.IMREAD_UNCHANGED)
            img = (img / 65535.0).astype(np.float32)
            
            if (cond == "real"):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            elif (cond == "synth"):
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
                img = img[ROI_y[depth_idx][0] : ROI_y[depth_idx][1], ROI_x[depth_idx][0] : ROI_x[depth_idx][1]]
                img = cv2.flip(cv2.flip(img, 0), 1)
                
            ROI_h, ROI_w = img.shape
            
            
            for row_idx in range(ROI_h):
            # for row_idx in [1530]: # test
                ## normalize x-axis and y-axis to 0 to 1
                x_coord = np.arange(ROI_w, dtype=float) * px_to_lengths[depth_idx]
                y_coord = img[row_idx, :]
                y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
                
                ## align plots to the point around y = 0.5 to x = 0.5
                middle_idx = ROI_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
                shift = ROI_w // 2 - middle_idx
                y_coord = ShiftArray(y_coord, shift)
                img[row_idx, :] = y_coord
                
                # plt.plot(x_coord, y_coord) # check
            
            y_coord = np.nanmean(img, axis=0)
            
            middle_idx = ROI_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
            x_coord -= x_coord[middle_idx]
            
            # shift = ROI_w // 2 - middle_idx
            # y_coord = ShiftArray(y_coord, shift)
            # y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
            
            ## cut signals outside of x-range
            x_min_idx = np.argmax(x_coord > end_pnts_list[focus_dist_idx][0]) - 1
            x_max_idx = np.argmin(x_coord < end_pnts_list[focus_dist_idx][1])
            y_coord = y_coord[x_min_idx : x_max_idx + 1]
            x_coord = x_coord[x_min_idx : x_max_idx + 1]
            
            ## normalize y-axis to 0 to 1 again
            y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
            
            ## Find 90% and 10% positions in [mm]
            y_90_idx = np.argmax(y_coord <= 0.9)
            # print(f"{y_coord[y_90_idx]:.4f} , {y_coord[y_90_idx + 1]:.4f}")
            x_90 = np.interp(0.9, y_coord[y_90_idx-1 : y_90_idx+1], x_coord[y_90_idx-1 : y_90_idx+1]) # [mm]
            
            y_10_idx = np.argmax(y_coord <= 0.1)
            # print(f"{y_coord[y_10_idx-1]:.4f} , {y_coord[y_10_idx]:.4f}")
            x_10 = np.interp(0.1, y_coord[y_10_idx-1 : y_10_idx+1], x_coord[y_10_idx-1 : y_10_idx+1]) # [mm]
            
            # print(f'{(x_10 - x_90):.4f}')
            
            if (cond == "real"):
                # real_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90) / px_to_lengths[depth_idx]
                real_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90)
            
            elif (cond == "synth"):
                # synth_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90) / px_to_lengths[depth_idx]
                synth_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90)
            
            if (viz):
                # plt.scatter(x_coord, y_coord,s=10)        
                plt.plot(x_coord, y_coord, label=f"d={actual_dists[depth_idx]} mm")
            
            # Y, X = FastDFT(y_coord, x_coord)
            # Y = (Y - np.min(Y)) / (np.max(Y) - np.min(Y))
            # plt.plot(X, Y, label=f"d={depth} mm")
            
        
        #### viz
        if (viz):
            plt.xlim(end_pnts_list[focus_dist_idx])
            # plt.xlim([-6, 6])
            plt.title(f'{cond}, U = {actual_dists[focus_dist_idx]} mm', fontsize=fig_font_size)
            
            plt.xlabel('aligned pixel position [mm]', fontsize=fig_font_size)
            plt.ylabel('relative intensity', fontsize=fig_font_size)
            plt.yticks(fontsize=fig_font_size)
            plt.xticks(fontsize=fig_font_size)
            
            # plt.xlabel('spacial frequency [cycle/mm]')
            # plt.ylabel('magnitude')
            
            plt.legend(fontsize=fig_font_size-2)
            plt.show()

#### linear regression ####

## Consider all focus distances
# slope, intercept, r_squared, _, _ = scipy.stats.linregress(
#     synth_defocus_D.reshape(-1), real_defocus_D.reshape(-1)
# )
# r_squared *= r_squared
# print(f"a={slope:.4f}, b={intercept:.4f}, r_squared={r_squared:.8f}")

## Only consider U = 150, 300 mm
# synth_defocus_D_ = np.delete(np.delete(synth_defocus_D, (4), axis=0), (4), axis=1)
# real_defocus_D_ = np.delete(np.delete(real_defocus_D, (4), axis=0), (4), axis=1)

synth_defocus_D_ = synth_defocus_D_[~np.eye(synth_defocus_D_.shape[0], dtype=bool)].reshape(synth_defocus_D_.shape[0], -1)
real_defocus_D_ = real_defocus_D_[~np.eye(real_defocus_D_.shape[0], dtype=bool)].reshape(real_defocus_D_.shape[0], -1)

slope, intercept, r_squared, _, _ = scipy.stats.linregress(
    # synth_defocus_D[:, :1].reshape(-1), real_defocus_D[:, :1].reshape(-1)
    synth_defocus_D_.reshape(-1),
    real_defocus_D_.reshape(-1),
)
r_squared *= r_squared
print(f"a={slope:.4f}, b={intercept:.4f}, r_squared={r_squared:.8f}")
RMSE = np.sqrt(np.mean((synth_defocus_D_ - real_defocus_D_)**2))
print(f"RMSE: {RMSE}")
"""

