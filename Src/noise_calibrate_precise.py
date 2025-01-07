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
num_area = 6
color_chs = ['(a) Red', '(b) Green', '(c) Blue']
num_ch = len(color_chs)
real_area_px_mapping = np.loadtxt("./noise_index_mask.txt", dtype=int, delimiter=',')
# QEs = [0.4453, 0.5621, 0.4713]
saturation_thres = 0.98
expsr2dv_biases = np.array([0.036228, 0.055865, 0.111530])
# expsr2dv_biases = np.array([0., 0., 0.])
# expsr2dv_biases *= 65535.0
# saturation_thres *= 65535.0

#### argument parameters ####
real_dir = "../Data/Real/NOISE_PNG/"

png_paths = glob.glob(os.path.join(real_dir, "*.png"))
png_names = []
for png_path in png_paths:
    png_names.append(png_path.split(os.sep)[-1])

png_names.sort()

Xs = [] # X = (real_area_RGB_mean - b) / ISO
Ys = [] # Y = real_area_RGB_var / ISO**2
# for png_name in png_names:
for png_name in [png_names[0]]: # test, N_040_ISO_0_t_0256
    
    aprtr_num, ISO, expsr_time = png_name[:-4].split('_')[1::2] # [1/10], [dB], [ms]
    
    # if (int(ISO) != 0):
    #     continue
    
    aprtr_num = int(aprtr_num) / 10.0 # [1/1]
    ISO = np.power(10, (int(ISO) / 20.0)) * 100.0 # [%]
    expsr_time = int(expsr_time) / 1000.0 # [sec]
    
    real_img_path = os.path.join(real_dir, png_name)
    
    real_img = cv2.imread(real_img_path, cv2.IMREAD_UNCHANGED)
    real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB) / 65535.0
    real_img_flat = real_img.reshape(-1, 3)
    
    
    # real_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
    # synth_area_RGB_means = np.zeros((num_ch, num_area), dtype=float)
    
    for area_ID_idx in range(num_area):
    # for area_ID_idx in grey_areaID_indices:
    # for area_ID_idx in [1]: # test
        area_ID = area_ID_idx + 1
        
        px_idxs = real_area_px_mapping[real_area_px_mapping[:, 0] == area_ID, 1]
        real_mean = np.mean(real_img_flat[px_idxs, :], axis=0)
        
        ## check if saturation, skip this data record
        # if ((real_mean > saturation_thres).any() or (real_mean - expsr2dv_biases < 0).any()):
        if ((real_mean > saturation_thres).any()):
            continue
        
        Xs.append((real_mean - expsr2dv_biases) / (ISO))
        # Xs.append(real_mean / ISO)
        Ys.append(np.var(real_img_flat[px_idxs, :], axis=0) / (ISO)**2)
        
Xs = np.vstack(Xs)
Ys = np.vstack(Ys)

# gamma = [1.20407, 1.32903, 1.07102]
gamma = [1.0, 1.0, 1.0]


slopes, intercepts, r_squareds = [], [], []
for ch_idx in range(num_ch):
    
    X = Xs[:, ch_idx].reshape(-1, 1)
    # X = np.log2(X)
    Y = np.power(Ys[:, ch_idx], 1/gamma[ch_idx])
    # Y = np.log2(Y)
    
    reg = LinearRegression().fit(X, Y)
    
    slopes.append(reg.coef_)
    intercepts.append(reg.intercept_)
    r_squareds.append(reg.score(X, Y))

slopes = np.hstack(slopes)
intercepts = np.hstack(intercepts)

noise_gains = np.sqrt(slopes)
sigma_reads = np.sqrt(intercepts)

print(f"noise_gains={noise_gains}")
print(f"sigma_reads={sigma_reads}")

#### viz ####
ch_idx = 1
fontsize = 15
plt.figure(dpi=200)
plt.scatter(Xs[:, ch_idx], np.power(Ys[:, ch_idx], 1/gamma[0]), s=3*fontsize)
plt.plot(
    Xs[:, ch_idx],
    slopes[ch_idx] * Xs[:, ch_idx] + intercepts[ch_idx],
    color='black'
)
# plt.ylim([0, 8e-8])
plt.xlabel("normalized DV mean [DV]", fontsize=fontsize)
plt.ylabel("normalized DV variance [DV]", fontsize=fontsize)
plt.xticks(fontsize=fontsize)
plt.yticks(fontsize=fontsize)
plt.yaxis.offsetText.set_fontsize(fontsize)
plt.show()




plt.show()


# slope, intercept, r_squared, _, _ = scipy.stats.linregress(
#     synth_area_weighted_RGB_means, real_area_RGB_means_flat
# )
# r_squared *= r_squared    


"""
#### check
for ch_idx in range(num_ch):
    
    plt.figure(dpi=200)
    
    ## before calibration
    plt.plot(synth_area_RGB_STDs[:, ch_idx], label="synth")
    
    ## after calibration
    # plt.plot(
    #     slopes[ch_idx] * synth_area_RGB_STDs[:, ch_idx] + intercepts[ch_idx],
    #     label="synth"
    # )
    
    
    # plt.plot(
    #     np.arange(1, num_area + 1),
    #     QEs[ch_idx] * slope * synth_area_RGB_means[ch_idx, :] + intercept
    # )
    
    plt.plot(real_area_RGB_STDs[:, ch_idx], label="real")
    
    plt.legend()
    plt.xlabel("block ID", fontsize=14)
    plt.ylabel("exposure amount", fontsize=14)
    plt.yticks(fontsize=14)
    plt.xticks(fontsize=14)
    # plt.ylim([0., 1.2])
    plt.title(f'{color_chs[ch_idx]}', fontsize=14)
    plt.show()
"""

# os.system('play -nq -t alsa synth {} sine {}'.format(sound_duration, sound_freq))
