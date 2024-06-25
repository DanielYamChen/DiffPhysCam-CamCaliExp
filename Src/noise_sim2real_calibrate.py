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
color_chs = ['(a) Red', '(b) Green', '(c) Blue']
num_ch = len(color_chs)
real_area_px_mapping = np.loadtxt("./real_index_mask.txt", dtype=int, delimiter=',')
synth_area_px_mapping = np.loadtxt("./synth_index_mask.txt", dtype=int, delimiter=',')
# QEs = [0.4453, 0.5621, 0.4713]
saturation_thres = 0.95
blocks_to_remove = [np.arange(0, 2000), np.arange(4300, 7000)]
blocks_to_remove = np.hstack(blocks_to_remove)

#### argument parameters ####
real_dir = "../Data/Real/EXPSR_PNG/"
synth_dir = "../Data/Synth/NOISE_PNG/"
# old_noise_gains = np.array([0.001000000, 0.001000000, 0.001000000]) # Round 0
# old_noise_gains = np.array([0.000623918, 0.000816842, 0.000810238]) # Round 1
# old_noise_gains = np.array([0.000389637, 0.000667594, 0.000656704]) # Round 2
# old_noise_gains = np.array([0.000011813, 0.000017228, 0.000021148]) # Round 3
old_noise_gains = np.array([3.810645e-7, 5.557419e-7, 6.821935e-7]) # Round 4


old_STD_reads =  np.array([0.0001998930, 0.0001998930, 0.0001998930])

png_paths = glob.glob(os.path.join(real_dir, "*.png"))
png_names = []
for png_path in png_paths:
    png_names.append(png_path.split(os.sep)[-1])

png_names.sort()

real_area_RGB_VARs = []
synth_area_RGB_VARs = []
Ys = []
Xs = []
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
        
        ## check if saturation, skip this data record
        if ((np.mean(real_img_flat[px_idxs, :], axis=0) > saturation_thres).any()):
            continue
        
        real_var = np.var(real_img_flat[px_idxs, :], axis=0)
        real_area_RGB_VARs.append(real_var)
        Ys.append(real_var / ISO**2 - old_STD_reads**2)
        
        px_idxs = synth_area_px_mapping[synth_area_px_mapping[:, 0] == area_ID, 1]
        synth_var = np.var(synth_img_flat[px_idxs, :], axis=0)
        synth_area_RGB_VARs.append(synth_var)
        Xs.append(synth_var / ISO**2 - old_STD_reads**2)
    
real_area_RGB_VARs = np.vstack(real_area_RGB_VARs)
synth_area_RGB_VARs = np.vstack(synth_area_RGB_VARs)
Ys = np.vstack(Ys)
Xs = np.vstack(Xs)

real_area_RGB_VARs = np.delete(real_area_RGB_VARs, blocks_to_remove, axis=0)
synth_area_RGB_VARs = np.delete(synth_area_RGB_VARs, blocks_to_remove, axis=0)
Ys = np.delete(Ys, blocks_to_remove, axis=0)
Xs = np.delete(Xs, blocks_to_remove, axis=0)


#### calculate RMSE
RMSE = np.sqrt(np.mean((synth_area_RGB_VARs - real_area_RGB_VARs)**2))
        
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
    X = Xs[:, ch_idx]
    X = X.reshape(-1, 1)
    Y = Ys[:, ch_idx]
    
    reg = LinearRegression(fit_intercept=False).fit(X, Y)
    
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
    
    ## before calibration
    plt.plot(synth_area_RGB_VARs[:, ch_idx], label="synth")
    
    ## after calibration
    # plt.plot(
    #     slopes[ch_idx] * synth_area_RGB_VARs[:, ch_idx] + intercepts[ch_idx],
    #     label="synth"
    # )
    
    # plt.plot(
    #     np.arange(1, num_area + 1),
    #     QEs[ch_idx] * slope * synth_area_RGB_means[ch_idx, :] + intercept
    # )
    
    plt.plot(real_area_RGB_VARs[:, ch_idx], label="real")
    # plt.plot(Xs[:, ch_idx], label='synth')
    # plt.plot(Ys[:, ch_idx], label='real')
    
    plt.legend()
    plt.xlabel("block ID", fontsize=14)
    plt.ylabel("exposure amount", fontsize=14)
    plt.yticks(fontsize=14)
    plt.xticks(fontsize=14)
    # plt.ylim([0., 1.2])
    plt.title(f'{color_chs[ch_idx]}', fontsize=14)
    plt.show()


os.system('play -nq -t alsa synth {} sine {}'.format(sound_duration, sound_freq))
