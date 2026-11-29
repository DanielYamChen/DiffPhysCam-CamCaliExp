#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate exposure-related parameters, including G_aggregator * QE, D_dark, and expsr2dv_biases, between synthetic radiances and real photos

@author: Bo-Hsun Chen
"""

import numpy as np
import glob
import os
import rawpy
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import scipy
import sklearn
from sklearn.linear_model import LinearRegression
from math import pi
import importlib.util
import sys
import torch
import json

###########################
#### Static parameters ####
###########################
device ="cuda"
num_area = 120
color_chs = ['(a) Red', '(b) Green', '(c) Blue']

# QEs = [0.4453, 0.5621, 0.4713]
saturation_thres = 0.99
img_w = 2048 # [px]
img_h = 1536 # [px]

focal_length = 0.005 # [m]
pixel_size = 3.45e-6 # [m]

## Lens parameters (Arducam LN042 5mm lens)
hFOV = 55.7 * pi / 180.0 # [rad]
sensor_width = 2 * focal_length * np.tan(hFOV / 2) # [m]

num_rounds = 4

## Paths
real_dir         = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/EXPSR_PNG/" # real photo path
radiance_path    = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Synth/EXPSR_PNG/radiance_expsr_calibrate.png" # synthetic radiance path
phys_cam_path    = "../../DiffPhysCam-NovelViewSynthesis/models/cam_model.py" # phys_cam model path
phys_cam_model_params_path = "../phys_cam_model_params_defocus_gaussian.json" # phys_cam model parameters path
real_index_mask_path  = "./real_index_mask.txt"
synth_index_mask_path = "./synth_index_mask.txt"
# synth_dir = "../Data/Synth/EXPSR_PNG/Round0_part1/"

### Derived parameters
num_ch = len(color_chs)
real_area_px_mapping = np.loadtxt(real_index_mask_path, dtype=int, delimiter=',')
synth_area_px_mapping = np.loadtxt(synth_index_mask_path, dtype=int, delimiter=',')
with open(phys_cam_model_params_path) as json_file:
    cam_params = json.load(json_file)

vignet_gain = cam_params["gain_params"]["vignet_gain"]

######################
######## MAIN ########
######################

#### import phys_cam model from DiffPhysCam-NovelViewSynthesis repo ####
spec = importlib.util.spec_from_file_location("phys_cam", phys_cam_path)
my_modules = importlib.util.module_from_spec(spec)
sys.modules["module.name"] = my_modules
spec.loader.exec_module(my_modules)
phys_cam = my_modules.PhysDiffCamera(img_h, img_w, 1234, 'cuda')

gain_params = {
    'defocus_gain': 0.,
    'defocus_bias': 0.,
    'vignet_gain': vignet_gain,
    'aggregator_gain': 1.0e8, # proportional gain of illumination aggregation, [1/1]
    'expsr2dv_gains': [1., 1., 1.],
    # 'expsr2dv_biases': [0., 0., 0.],
    'expsr2dv_gamma': 0.,
    'expsr2dv_crf_type': 'linear',
    'max_CoC': 31,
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
    "defocus_blur": False,
    "aggregate": True,
    "add_noise": False,
    "expsr2dv": True,
}

## Read synthetic radiance
radiance = cv2.imread(radiance_path, cv2.IMREAD_UNCHANGED)
radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
radiance = radiance.astype(float) / np.iinfo(radiance.dtype).max

# [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
# cam_ctrl_params = [4.0, 0.256, 100, 0.005, 0.]  # debug

# img = phys_cam(
#     torch.tensor(radiance).unsqueeze(0).to(device),
#     None,
#     torch.tensor([cam_ctrl_params], dtype=torch.float32),
#     -1, -1,
# )[0].cpu().numpy()


# synth_RGB_dark_current = np.array([1.0, 1.0, 1.0], dtype=float) # Round 0
# synth_RGB_dark_current = np.array([0.000177714, 0.000265568, 0.000650614], dtype=float) # Round 1
# synth_RGB_dark_current = np.array([0.000139634, 0.00031609, 0.000671544], dtype=float) # Round 2
# synth_RGB_dark_current = np.array([0.000166311, 0.000341295, 0.000680946], dtype=float) # Round 3

png_paths = glob.glob(os.path.join(real_dir, "*.png"))
png_names = []
for png_path in png_paths:
    png_names.append(png_path.split(os.sep)[-1])

png_names.sort()

#################################### Formula ##################################
## photo <-> (aggregator_gain * ISO * expsr_time * radiance / aprtr_num**2) * rgb_QEs + (ISO * expsr_time) * dark_currents + expsr2dv_biases
## photo <-> ISO * expsr_time * (C * radiance / aprtr_num**2 * rgb_QEs + dark_currents) + expsr2dv_biases
##
###############################################################################
### initial values of parameters for calibration
rgb_QEs = np.array([1.0, 1.0, 1.0], dtype=float)
gain_params['expsr2dv_biases'] = [0., 0., 0.]
synth_RGB_dark_current = np.array([1.0, 1.0, 1.0], dtype=float) # Round 0

#### Iterative linear regression
for round_idx in range(num_rounds):
    phys_cam.SetModelParameters(sensor_width, pixel_size, max_scene_light, rgb_QEs, gain_params, noise_params)
    
    real_area_RGB_means = []
    synth_area_RGB_means = []
    synth_RGB_dark_signals = []
    
    for png_name_idx in range(len(png_names)):
    # for png_name_idx in range(5): # debug
        png_name = png_names[png_name_idx]
        aprtr_num, ISO, expsr_time = png_name[:-4].split('_')[1::2] # [1/10], [dB], [ms]
        
        aprtr_num = int(aprtr_num) / 10.0 # [1/1]
        ISO = np.power(10, (int(ISO) / 20.0)) * 100.0 # [%]
        expsr_time = int(expsr_time) / 1000.0 # [sec]
        
        photo_path = os.path.join(real_dir, png_name)
        
        photo = cv2.imread(photo_path, cv2.IMREAD_UNCHANGED)
        photo = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB).astype(float) / np.iinfo(photo.dtype).max
        # plt.imshow(photo)
        # plt.show()
        photo_flat = photo.reshape(-1, 3)
        
        # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
        cam_config = [aprtr_num, expsr_time, ISO, 0.005, 0.]  # debug
    
        img = phys_cam(
            torch.tensor(radiance).unsqueeze(0).to(device),
            None,
            torch.tensor([cam_config], dtype=torch.float32),
            -1, -1,
        )[0].cpu().numpy()
        
        # plt.imshow(img)
        # plt.show()
        
        img_flat = img.reshape(-1, 3)
        
        for area_ID_idx in range(num_area):
        # for area_ID_idx in [1]: # debug
            area_ID = area_ID_idx + 1
            
            px_idxs = real_area_px_mapping[real_area_px_mapping[:, 0] == area_ID, 1]
            real_mean = np.mean(photo_flat[px_idxs, :], axis=0)
            
            ## check if saturation, skip this data record
            if ((real_mean > saturation_thres).any()):
                continue
            
            real_area_RGB_means.append(real_mean)
            
            px_idxs = synth_area_px_mapping[synth_area_px_mapping[:, 0] == area_ID, 1]
            synth_mean = np.mean(img_flat[px_idxs, :], axis=0)
            synth_area_RGB_means.append(synth_mean)
            
            synth_RGB_dark_signals.append(ISO * expsr_time * synth_RGB_dark_current)
            
        ## log
        # if ((png_name_idx + 1) % 10 == 0):
        #     print(f"Img[{png_name_idx + 1} / {len(png_names)}]")
        
    real_area_RGB_means = np.vstack(real_area_RGB_means)
    synth_area_RGB_means = np.vstack(synth_area_RGB_means)
    synth_RGB_dark_signals = np.vstack(synth_RGB_dark_signals)
    
    ## calculate RMSE
    # RMSE = np.sqrt(np.mean((synth_area_RGB_means + synth_RGB_dark_signals - real_area_RGB_means)**2))
    # print(f"\nRound {round_idx}, RMSE: {RMSE:.6f}")
    
    print("")
    print("(Red, Green, Blue)")
    print(f"QEs: {rgb_QEs[0]:.5f}, {rgb_QEs[1]:.5f}, {rgb_QEs[2]:.5f}")
    print(f"D_darks: {synth_RGB_dark_current[0]:.9f}, {synth_RGB_dark_current[1]:.9f}, {synth_RGB_dark_current[2]:.9f}")
    print(f"expsr2dv_biases: {gain_params['expsr2dv_biases'][0]:.6f}, {gain_params['expsr2dv_biases'][1]:.6f}, {gain_params['expsr2dv_biases'][2]:.6f}")

    #### Do linear regression ####
    slopes, intercepts, r_squareds = [], [], []
    for ch_idx in range(num_ch):
        X = np.vstack([synth_area_RGB_means[:, ch_idx], synth_RGB_dark_signals[:, ch_idx]]).T
        # X = np.vstack([synth_area_RGB_means[:, ch_idx], synth_RGB_dark_signals[:, ch_idx], np.ones(len(synth_area_RGB_means))]).T
        Y = real_area_RGB_means[:, ch_idx]
        
        reg = LinearRegression().fit(X, Y)
        # reg = np.linalg.lstsq(X, Y)
        
        slopes.append(reg.coef_)
        intercepts.append(reg.intercept_)
        # r_squareds.append(reg.score(X, Y))
        # slopes.append(reg[0][0:2])
        # intercepts.append(reg[0][2])
    
    #### viz check ####
    if (round_idx == num_rounds - 1): # last round
        for ch_idx in range(num_ch):
            
            plt.figure(dpi=200, figsize=[12.8, 3.2])
            
            plt.plot(real_area_RGB_means[:, ch_idx], linewidth=1.0, label="real")
            
            ## before calibration
            plt.plot(synth_area_RGB_means[:, ch_idx], linewidth=1.0, label="synth")
            
            ## after calibration
            # plt.plot(
            #     slopes[ch_idx][0] * synth_area_RGB_means[:, ch_idx] + slopes[ch_idx][1] * synth_RGB_dark_signals[:, ch_idx] + intercepts[ch_idx],
            #     label="synth"
            # )
            
            # plt.plot(
            #     np.arange(1, num_area + 1),
            #     QEs[ch_idx] * slope * synth_area_RGB_means[ch_idx, :] + intercept
            # )

            plt.legend(fontsize=12)
            plt.xlabel("block ID", fontsize=14)
            plt.ylabel("mean digital value", fontsize=14)
            plt.yticks(fontsize=14)
            plt.xticks([])
            # plt.ylim([0., 1.2])
            plt.title(f'{color_chs[ch_idx]}', fontsize=14)
            plt.show(block=False)
            
            ## Calculate mean/STD of error rates
            real_vals = real_area_RGB_means[:, ch_idx]
            synth_vals = synth_area_RGB_means[:, ch_idx]
            mean_abs_err = np.mean(np.abs(synth_vals - real_vals))
            std_abs_err = np.std(np.abs(synth_vals - real_vals))
            print(f"mean/std abs error: {(mean_abs_err): .6f} +/- {(std_abs_err): .6f}")
            
    
    ## Iterate parameters
    for ch_idx in range(num_ch):
        rgb_QEs[ch_idx] *= slopes[ch_idx][0]
        synth_RGB_dark_current[ch_idx] *= slopes[ch_idx][1]
        gain_params['expsr2dv_biases'][ch_idx] = slopes[ch_idx][0] * gain_params['expsr2dv_biases'][ch_idx] + intercepts[ch_idx]

plt.show(block=True)

########################### old version #################    
"""
synth_RGB_dark_current = np.array([1.0, 1.0, 1.0], dtype=float) # Round 0
# synth_RGB_dark_current = np.array([0.000177714, 0.000265568, 0.000650614], dtype=float) # Round 1
# synth_RGB_dark_current = np.array([0.000139634, 0.00031609, 0.000671544], dtype=float) # Round 2
# synth_RGB_dark_current = np.array([0.000166311, 0.000341295, 0.000680946], dtype=float) # Round 3

png_paths = glob.glob(os.path.join(real_dir, "*.png"))
png_names = []
for png_path in png_paths:
    png_names.append(png_path.split(os.sep)[-1])

png_names.sort()
real_area_RGB_means = []
synth_area_RGB_means = []
synth_RGB_dark_noises = []
# for png_name in png_names:
for png_name in png_names[:5]: # test
    
    aprtr_num, ISO, expsr_time = png_name[:-4].split('_')[1::2] # [1/10], [dB], [ms]
    
    aprtr_num = int(aprtr_num) / 10.0 # [1/1]
    ISO = np.power(10, (int(ISO) / 20.0)) * 100.0 # [%]
    expsr_time = int(expsr_time) / 1000.0 # [sec]
    
    real_img_path = os.path.join(real_dir, png_name)
    synth_img_path = os.path.join(synth_dir, png_name)
    
    real_img = cv2.imread(real_img_path, cv2.IMREAD_UNCHANGED)
    real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB) / 65535.0
    real_img_flat = real_img.reshape(-1, 3)
    
    synth_img = cv2.imread(synth_img_path, cv2.IMREAD_UNCHANGED)
    synth_img = cv2.cvtColor(synth_img, cv2.COLOR_BGRA2RGB) / 65535.0
    synth_img_flat = synth_img.reshape(-1, 3)
    
    # real_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
    # synth_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
    
    for area_ID_idx in range(num_area):
    # for area_ID_idx in [1]: # test
        area_ID = area_ID_idx + 1
        
        px_idxs = real_area_px_mapping[real_area_px_mapping[:, 0] == area_ID, 1]
        real_mean = np.mean(real_img_flat[px_idxs, :], axis=0)
        
        ## check if saturation, skip this data record
        if ((real_mean > saturation_thres).any()):
            continue
        
        real_area_RGB_means.append(real_mean)
        
        px_idxs = synth_area_px_mapping[synth_area_px_mapping[:, 0] == area_ID, 1]
        synth_mean = np.mean(synth_img_flat[px_idxs, :], axis=0)
        synth_area_RGB_means.append(synth_mean)
        
        synth_RGB_dark_noises.append(ISO * expsr_time * synth_RGB_dark_current)
    
real_area_RGB_means = np.vstack(real_area_RGB_means)
synth_area_RGB_means = np.vstack(synth_area_RGB_means)
synth_RGB_dark_noises = np.vstack(synth_RGB_dark_noises)

#### calculate RMSE
RMSE = np.sqrt(np.mean((synth_area_RGB_means + synth_RGB_dark_noises - real_area_RGB_means)**2))
        
#### check
# plt.figure(dpi=150)
# plt.plot(synth_area_RGB_means[0, :])
# plt.plot(real_area_RGB_means[0, :])
# plt.show()

# synth_area_weighted_RGB_means = [QEs[0] * synth_area_RGB_means[0, :], 
#                                   QEs[1] * synth_area_RGB_means[1, :],
#                                   QEs[2] * synth_area_RGB_means[2, :]]
# synth_area_weighted_RGB_means = np.hstack(synth_area_weighted_RGB_means)
# real_area_RGB_means_flat = real_area_RGB_means.reshape(-1)


slopes, intercepts, r_squareds = [], [], []
for ch_idx in range(num_ch):
    X = np.vstack([synth_area_RGB_means[:, ch_idx], synth_RGB_dark_noises[:, ch_idx], np.ones(len(synth_area_RGB_means))]).T
    # X = np.vstack([synth_area_RGB_means[:, ch_idx], np.ones(len(synth_area_RGB_means))]).T
    Y = real_area_RGB_means[:, ch_idx]
    foo = np.linalg.lstsq(X, Y)
    assert False
    
    reg = LinearRegression().fit(X.tolist(), Y.tolist())
    
    slopes.append(reg.coef_)
    intercepts.append(reg.intercept_)
    r_squareds.append(reg.score(X, Y))

# slope, intercept, r_squared, _, _ = scipy.stats.linregress(
#     synth_area_weighted_RGB_means, real_area_RGB_means_flat
# )
# r_squared *= r_squared    
"""

"""
#### check
for ch_idx in range(num_ch):
    
    plt.figure(dpi=200)
    
    ## before calibration
    # plt.plot(synth_area_RGB_means[ch_idx, :], label="synth")
    
    ## after calibration
    plt.plot(
        slopes[ch_idx][0] * synth_area_RGB_means[:, ch_idx] + slopes[ch_idx][1] * synth_RGB_dark_noises[:, ch_idx] + intercepts[ch_idx],
        label="synth"
    )
    
    
    # plt.plot(
    #     np.arange(1, num_area + 1),
    #     QEs[ch_idx] * slope * synth_area_RGB_means[ch_idx, :] + intercept
    # )
    
    plt.plot(real_area_RGB_means[:, ch_idx], label="real")
    
    plt.legend()
    plt.xlabel("block ID", fontsize=14)
    plt.ylabel("exposure amount", fontsize=14)
    plt.yticks(fontsize=14)
    plt.xticks(fontsize=14)
    # plt.ylim([0., 1.2])
    plt.title(f'{color_chs[ch_idx]}', fontsize=14)
    plt.show()
"""