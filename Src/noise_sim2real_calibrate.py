#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate exposure gap between synthetic images and real photos

@author: Bo-Hsun Chen
"""


import numpy as np
import glob
import os
import rawpy
import cv2
import matplotlib.pyplot as plt
import scipy
from sklearn.linear_model import LinearRegression

sound_duration = 0.5  # seconds
sound_freq = 440  # Hz

#### static parameters ####
num_area = 120

grey_areaID_indices = np.hstack([np.arange(48, 54)])
expsr2dv_biases = np.array([0.036228, 0.055865, 0.111530])

color_chs = ['(a) Red', '(b) Green', '(c) Blue']
num_ch = len(color_chs)

# real_area_px_mapping = np.loadtxt("./real_index_mask.txt", dtype=int, delimiter=',')
real_area_px_mapping = np.loadtxt("./noise_index_mask.txt", dtype=int, delimiter=',')
synth_area_px_mapping = np.loadtxt("./synth_index_mask.txt", dtype=int, delimiter=',')

saturation_thres = 0.98

blocks_to_remove = [np.arange(0, 2000), np.arange(4300, 7000)]
blocks_to_remove = np.hstack(blocks_to_remove)

#### argument parameters ####
# real_dir = "../Data/Real/EXPSR_PNG/"
real_dir = "../Data/Real/NOISE_PNG/"
synth_dir = "../Data/Synth/NOISE_PNG/"
synth_base_dir = "../Data/Synth/EXPSR_PNG/Round3/"


# old_noise_gains = np.array([0.001000000, 0.001000000, 0.001000000]) # Round 0
# old_noise_gains = np.array([0.000623918, 0.000816842, 0.000810238]) # Round 1
# old_noise_gains = np.array([0.000389637, 0.000667594, 0.000656704]) # Round 2
# old_noise_gains = np.array([0.000011813, 0.000017228, 0.000021148]) # Round 3
# old_noise_gains = np.array([3.810645e-7, 5.557419e-7, 6.821935e-7]) # Round 4
# old_noise_gains = np.array([0., 0., 0.])
# old_noise_gains = np.array([1e-4, 1e-4, 1e-4]) # Round 0
# old_noise_gains = np.array([5.91994e-05, 7.86442e-05, 8.02565e-05]) # Round 1
# old_noise_gains = np.array([2.05073e-05, 2.9426e-05, 3.40499e-05]) # Round my-hand 1
# old_noise_gains = np.array([5.89027e-06, 1.00012e-05, 1.52276e-05]) # Round my-hand 2

old_noise_gains = np.array([0.00182512, 0.00215293, 0.00318984]) # precise experiment results, N_040_ISO_00_t_0256

# old_STD_reads = np.array([0.0001998930, 0.0001998930, 0.0001998930]) # nominal values
old_STD_reads = np.array([2.56849e-05, 4.08999e-05, 8.33132e-05]) # precise experiment results, N_040_ISO_00_t_0256
# old_STD_reads = np.array([2.56849e-05, 4.08999e-05, 8.33132e-05]) # Round 0
# old_STD_reads = np.array([4.84187e-05, 2.52453e-05, 1.01468e-4]) # Round 1
# old_STD_reads = np.array([2.64938e-05, 2.15296e-05, 4.986e-05]) # Round my-hand 1
# old_STD_reads = np.array([2.56883e-05, 4.04086e-05, 3.05255e-05]) # Round my-hand 2

#### base bug fixed ####
# old_noise_gains = np.array([1e-3, 1e-3, 1e-3]) # Round 0
# old_noise_gains = np.array([0.01723435, 0.01314400, 0.01024050]) # Round 1
# old_noise_gains = np.array([0.00360393, 0.00376587, 0.00496693]) # Round 2


# old_STD_reads = np.array([2.56849e-05, 4.08999e-05, 8.33132e-05]) # Round 0
# old_STD_reads = np.array([0.00038671, 0.00047072, 0.00075149]) # Round 1
# old_STD_reads = np.array([8.08661744e-05, 1.30174042e-04, 3.34242065e-04]) # Round 2




png_paths = glob.glob(os.path.join(real_dir, "*.png"))
png_names = []
for png_path in png_paths:
    png_names.append(png_path.split(os.sep)[-1])

png_names.sort()

real_area_RGB_VARs = []
synth_area_RGB_VARs = []
Ys = []
Xs = []
ISOs = []
real_area_RGB_means = []
synth_area_RGB_means = []
for png_name in png_names:
# for png_name in png_names[:5]: # test
    
    aprtr_num, ISO, expsr_time = png_name[:-4].split('_')[1::2] # [1/10], [dB], [ms]
    
    aprtr_num = int(aprtr_num) / 10.0 # [1/1]
    ISO = np.power(10, (int(ISO) / 20.0)) * 100.0 # [%]
    expsr_time = int(expsr_time) / 1000.0 # [sec]
    
    real_img_path = os.path.join(real_dir, png_name)
    synth_img_path = os.path.join(synth_dir, png_name)
    synth_base_img_path = os.path.join(synth_base_dir, png_name)
    
    real_img = cv2.imread(real_img_path, cv2.IMREAD_UNCHANGED)
    real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB) / 65535.0
    real_img_flat = real_img.reshape(-1, 3)
    
    synth_img = cv2.imread(synth_img_path, cv2.IMREAD_UNCHANGED)
    synth_img = cv2.cvtColor(synth_img, cv2.COLOR_BGRA2RGB) / 65535.0
    synth_img_flat = synth_img.reshape(-1, 3)
    
    synth_base_img = cv2.imread(synth_base_img_path, cv2.IMREAD_UNCHANGED)
    synth_base_img = cv2.cvtColor(synth_base_img, cv2.COLOR_BGRA2RGB) / 65535.0
    synth_base_img_flat = synth_base_img.reshape(-1, 3)
    
    # real_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
    # synth_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
    
    for area_ID_idx in grey_areaID_indices:
    # for area_ID_idx in range(num_area):
    # for area_ID_idx in [1]: # test
        synth_area_ID = area_ID_idx + 1     # 49, 50, 51, 52, 53, 54
        real_area_ID = 55 - synth_area_ID   #  6,  5,  4,  3,  2,  1
        # real_area_ID = area_ID_idx + 1 
        
        real_px_idxs = real_area_px_mapping[real_area_px_mapping[:, 0] == real_area_ID, 1]
        real_mean = np.mean(real_img_flat[real_px_idxs, :], axis=0)
        
        synth_px_idxs = synth_area_px_mapping[synth_area_px_mapping[:, 0] == synth_area_ID, 1]
        synth_mean = np.mean(synth_img_flat[synth_px_idxs, :], axis=0)
        
        ## check if saturation, skip this data record
        if ((real_mean > saturation_thres).any() or (real_mean - expsr2dv_biases < 0).any()):
        # if (real_mean > saturation_thres).any()):
            continue
        
        if ((synth_mean > saturation_thres).any() or (synth_mean - expsr2dv_biases < 0).any()):
        # if (synth_mean > saturation_thres).any()):
            continue
        
        real_var = np.var(real_img_flat[real_px_idxs, :], axis=0)
        real_area_RGB_VARs.append(real_var)
        real_area_RGB_means.append(real_mean)
        # Ys.append(real_var / ISO**2 - old_STD_reads**2)
        Ys.append(real_var / ISO**2)
        ISOs.append(ISO)
        
        synth_var = np.var(synth_img_flat[synth_px_idxs, :] - synth_base_img_flat[synth_px_idxs, :], axis=0)
        synth_area_RGB_VARs.append(synth_var)
        synth_area_RGB_means.append(synth_mean)
        # Xs.append(synth_var / ISO**2 - old_STD_reads**2)
        Xs.append(synth_var / ISO**2)
    
real_area_RGB_VARs = np.vstack(real_area_RGB_VARs)
synth_area_RGB_VARs = np.vstack(synth_area_RGB_VARs)
real_area_RGB_means = np.vstack(real_area_RGB_means)
synth_area_RGB_means = np.vstack(synth_area_RGB_means)
Ys = np.vstack(Ys)
Xs = np.vstack(Xs)
ISOs = np.hstack(ISOs)


# real_area_RGB_VARs = np.delete(real_area_RGB_VARs, blocks_to_remove, axis=0)
# synth_area_RGB_VARs = np.delete(synth_area_RGB_VARs, blocks_to_remove, axis=0)
# Ys = np.delete(Ys, blocks_to_remove, axis=0)
# Xs = np.delete(Xs, blocks_to_remove, axis=0)


#### calculate RMSE
RMSE = np.sqrt(np.mean((synth_area_RGB_VARs - real_area_RGB_VARs)**2))
        
#### check
# plt.figure(dpi=100)
# plt.scatter(np.log2((synth_area_RGB_means - expsr2dv_biases)[:, 0] / ISOs), np.log2(synth_area_RGB_VARs[:, 0] / ISOs**2))
# # plt.plot(Ys)
# plt.title("var/mean")
# plt.show()

slopes, intercepts, r_squareds = [], [], []
for ch_idx in range(num_ch):
    X = Xs[:, ch_idx]
    X = X.reshape(-1, 1)
    Y = Ys[:, ch_idx]
    
    reg = LinearRegression(fit_intercept=True).fit(X, Y)
    
    slopes.append(reg.coef_)
    intercepts.append(reg.intercept_)
    r_squareds.append(reg.score(X, Y))

slopes = np.hstack(slopes)
intercepts = np.hstack(intercepts)

new_STD_reads = slopes * (old_STD_reads**2) + intercepts
new_STD_reads = np.sqrt(new_STD_reads)
new_noise_gains = np.sqrt(slopes) * old_noise_gains

# slope, intercept, r_squared, _, _ = scipy.stats.linregress(
#     synth_area_weighted_RGB_means, real_area_RGB_means_flat
# )
# r_squared *= r_squared    


#### check
for ch_idx in range(num_ch):
    
    plt.figure(dpi=100)
    
    plt.scatter(
        (real_area_RGB_means - expsr2dv_biases)[:, ch_idx] / ISOs,
        np.sqrt(real_area_RGB_VARs[:, 0] / ISOs**2),
        label="real"
    )
    # plt.plot(real_area_RGB_VARs[:, ch_idx], label="real")
    
    ## before calibration
    plt.scatter(
        (synth_area_RGB_means - expsr2dv_biases)[:, ch_idx] / ISOs,
        np.sqrt(synth_area_RGB_VARs[:, ch_idx] / ISOs**2),
        label="synth"
    )
    
    # plot(synth_area_RGB_VARs[:, ch_idx], label="synth")
    
    ## after calibration
    # plt.scatter(
    #     (synth_area_RGB_means - expsr2dv_biases)[:, ch_idx] / ISOs,
    #     slopes[ch_idx] * synth_area_RGB_VARs[:, ch_idx] / ISOs**2 + intercepts[ch_idx],
    #     label="synth"
    # )
    
    # plt.plot(Xs[:, ch_idx], label='synth')
    # plt.plot(Ys[:, ch_idx], label='real')
    
    plt.legend()
    plt.xlabel("mean", fontsize=14)
    plt.ylabel("variance", fontsize=14)
    plt.yticks(fontsize=14)
    plt.xticks(fontsize=14)
    # plt.ylim([0., 1.2])
    plt.title(f'{color_chs[ch_idx]}', fontsize=14)
    plt.show()


os.system('play -nq -t alsa synth {} sine {}'.format(sound_duration, sound_freq))


"""
manual_slopes = [1.31238329, 2.16746811, 1.87379798]
manual_intercepts = [-2.68494825e-09, -1.14835080e-08, -5.19534939e-08]
#### check
# for ch_idx in range(num_ch):
for ch_idx in [2]:
    
    plt.figure(dpi=100)
    
    plt.scatter(
        (real_area_RGB_means - expsr2dv_biases)[:, ch_idx] / ISOs,
        np.sqrt(real_area_RGB_VARs[:, ch_idx] / ISOs**2),
        label="real"
    )
    
    ## after calibration
    plt.scatter(
        (synth_area_RGB_means - expsr2dv_biases)[:, ch_idx] / ISOs,
        np.sqrt(manual_slopes[ch_idx] * synth_area_RGB_VARs[:, ch_idx] / ISOs**2 + manual_intercepts[ch_idx]),
        label="synth"
    )
    
    plt.legend()
    plt.xlabel("mean", fontsize=14)
    plt.ylabel("variance", fontsize=14)
    plt.yticks(fontsize=14)
    plt.xticks(fontsize=14)
    # plt.ylim([0., 1.2])
    plt.title(f'{color_chs[ch_idx]}', fontsize=14)
    plt.show()

new_STD_reads = manual_slopes * (old_STD_reads**2) + manual_intercepts
new_STD_reads = np.sqrt(new_STD_reads)
new_noise_gains = np.sqrt(manual_slopes) * old_noise_gains
"""

