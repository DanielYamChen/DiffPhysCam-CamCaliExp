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

#### static parameters ####
num_area = 120
color_chs = ['(a) Red', '(b) Green', '(c) Blue']
num_ch = len(color_chs)
real_area_px_mapping = np.loadtxt("./real_index_mask.txt", dtype=int, delimiter=',')
synth_area_px_mapping = np.loadtxt("./synth_index_mask.txt", dtype=int, delimiter=',')
# QEs = [0.4453, 0.5621, 0.4713]
saturation_thres = 0.99

# synth_RGB_dark_current = np.array([1.0, 1.0, 1.0], dtype=float) # Round 0
# synth_RGB_dark_current = np.array([0.000177714, 0.000265568, 0.000650614], dtype=float) # Round 1
# synth_RGB_dark_current = np.array([0.000139634, 0.00031609, 0.000671544], dtype=float) # Round 2
synth_RGB_dark_current = np.array([0.000166311, 0.000341295, 0.000680946], dtype=float) # Round 3

#### argument parameters ####
real_dir = "../Data/Real/EXPSR_PNG/"
synth_dir = "../Data/Synth/EXPSR_PNG/"

png_paths = glob.glob(os.path.join(real_dir, "*.png"))
png_names = []
for png_path in png_paths:
    png_names.append(png_path.split(os.sep)[-1])

png_names.sort()

real_area_RGB_means = []
synth_area_RGB_means = []
synth_RGB_dark_noises = []
for png_name in png_names:
# for png_name in png_names[:5]: # test
    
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
    X = np.vstack([synth_area_RGB_means[:, ch_idx], synth_RGB_dark_noises[:, ch_idx]]).T
    Y = real_area_RGB_means[:, ch_idx]
    
    reg = LinearRegression().fit(X, Y)
    
    slopes.append(reg.coef_)
    intercepts.append(reg.intercept_)
    r_squareds.append(reg.score(X, Y))

# slope, intercept, r_squared, _, _ = scipy.stats.linregress(
#     synth_area_weighted_RGB_means, real_area_RGB_means_flat
# )
# r_squared *= r_squared    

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