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

#### static parameters ####
num_area = 120
color_chs = ['Red', 'Green', 'Blue']
num_ch = len(color_chs)
real_area_px_mapping = np.loadtxt("./real_index_mask.txt", dtype=int, delimiter=',')
synth_area_px_mapping = np.loadtxt("./synth_index_mask.txt", dtype=int, delimiter=',')

#### argument parameters ####
real_dir = "../Data/Real/EXPSR_PNG/"
synth_dir = "../Data/Synth/EXPSR_PNG/"


aprtr_num, ISO, expsr_time = 4.0, 0, 256 
img_path = "N_" + str(int(aprtr_num * 10)).zfill(3) + "_ISO_" + str(ISO).zfill(2) + "_t_" + str(expsr_time).zfill(4) + ".png"

real_img_path = real_dir + img_path
synth_img_path = synth_dir + img_path

real_img = cv2.imread(real_img_path, cv2.IMREAD_UNCHANGED)
real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB) / 65535.0
real_img_flat = real_img.reshape(-1, 3)

synth_img = cv2.imread(synth_img_path, cv2.IMREAD_UNCHANGED)
synth_img = cv2.cvtColor(synth_img, cv2.COLOR_BGRA2RGB) / 65535.0
synth_img_flat = synth_img.reshape(-1, 3)

real_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
synth_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
for area_ID_idx in range(num_area):
# for area_ID_idx in [1]: # test
    area_ID = area_ID_idx + 1
    
    px_idxs = synth_area_px_mapping[synth_area_px_mapping[:, 0] == area_ID, 1]
    for ch_idx in range(num_ch):
        synth_area_RGB_means[ch_idx, area_ID_idx] = np.mean(synth_img_flat[px_idxs, ch_idx])
    
    px_idxs = real_area_px_mapping[real_area_px_mapping[:, 0] == area_ID, 1]
    for ch_idx in range(num_ch):
        real_area_RGB_means[ch_idx, area_ID_idx] = np.mean(real_img_flat[px_idxs, ch_idx])
    
        
        
#### check
# plt.figure(dpi=150)
# plt.bar(np.arange(1, num_area + 1), synth_area_RGB_means[1, :])
# plt.show()
# plt.figure(dpi=150)
# plt.bar(np.arange(1, num_area + 1), real_area_RGB_means[1, :])
# plt.show()

slopes, intercepts, r_squareds = [], [], []
for ch_idx in range(num_ch):
    slope, intercept, r_squared, _, _ = scipy.stats.linregress(
        synth_area_RGB_means[ch_idx, :], real_area_RGB_means[ch_idx, :]
    )
    r_squared *= r_squared    
    slopes.append(slope)
    intercepts.append(intercept)
    r_squareds.append(r_squared)

#### check
for ch_idx in range(num_ch):
    plt.figure(dpi=150)
    plt.plot(np.arange(1, num_area + 1), synth_area_RGB_means[ch_idx, :], label="synth")
    # plt.plot(np.arange(1, num_area + 1), slopes[ch_idx] * synth_area_RGB_means[ch_idx, :] + intercepts[ch_idx])
    plt.plot(np.arange(1, num_area + 1), real_area_RGB_means[ch_idx, :], label="real")
    plt.xlabel("area ID")
    plt.ylabel("exposure amount")
    plt.title(f'{color_chs[ch_idx]}')
    plt.show()