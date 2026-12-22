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
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import scipy
from sklearn.linear_model import LinearRegression
import argparse
import json

#########################
#### Parse arguments ####
#########################
parser = argparse.ArgumentParser(description='noise_calibrate_precise')
parser.add_argument('--viz_result', action='store_true', help='visualize result')

args = parser.parse_args()
viz_result = args.viz_result

## Debug
# viz_result = True

####################
#### Parameters ####
####################

#### Paths
real_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/NOISE_PNG/"
noise_index_mask_path = "./noise_index_mask.txt"
phys_cam_model_params_path = "../phys_cam_model_params_defocus_gaussian.json" # phys_cam model parameters path

#### General parameters ####
sound_duration = 0.5  # seconds
sound_freq = 440  # Hz

saturation_thres = 0.98

num_area = 6
color_chs = ['(a) Red', '(b) Green', '(c) Blue']
num_ch = len(color_chs)

#### Derived parameters ####
real_area_px_mapping = np.loadtxt(noise_index_mask_path, dtype=int, delimiter=',')
# QEs = [0.4453, 0.5621, 0.4713]

with open(phys_cam_model_params_path) as json_file:
    cam_params = json.load(json_file)

expsr2dv_biases = cam_params["gain_params"]["expsr2dv_biases"]
gamma = cam_params["gain_params"]["expsr2dv_gamma"] * np.ones(3, dtype=float)
# gamma = [1.20407, 1.32903, 1.07102]

# expsr2dv_biases = np.array([0., 0., 0.])
# expsr2dv_biases *= 65535.0
# saturation_thres *= 65535.0

######################
######## MAIN ########
######################

png_paths = glob.glob(os.path.join(real_dir, "*.png"))
assert (len(png_paths) > 0), f"No png photos found in {real_dir}"
png_names = []
for png_path in png_paths:
    png_names.append(png_path.split(os.sep)[-1])

png_names.sort()

img_names = [] # names of images with valid data records
img_Xs = [] # per image, X = (real_area_RGB_mean - b) / ISO, shape (num_valid_area, num_ch)
img_Ys = [] # per image, Y = real_area_RGB_var / ISO**2, shape (num_valid_area, num_ch)
for png_name in png_names:
# for png_name in [png_names[0]]: # test, N_040_ISO_00_t_0256

    Xs = []
    Ys = []
    aprtr_num, ISO, expsr_time = png_name[:-4].split('_')[1::2] # [1/10], [dB], [ms]
    
    # if (int(ISO) != 0):
    #     continue
    
    aprtr_num = int(aprtr_num) / 10.0 # [1/1]
    ISO = np.power(10, (int(ISO) / 20.0)) * 100.0 # [%]
    expsr_time = int(expsr_time) / 1000.0 # [sec]
    
    real_img_path = os.path.join(real_dir, png_name)
    
    real_img = cv2.imread(real_img_path, cv2.IMREAD_UNCHANGED)
    real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB).astype(float) / np.iinfo(real_img.dtype).max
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

    ## need at least 2 valid data records to fit a line
    if (len(Xs) < 2):
        print(f"[skip] {png_name}: only {len(Xs)} unsaturated area(s)")
        continue

    img_names.append(png_name)
    img_Xs.append(np.vstack(Xs))
    img_Ys.append(np.vstack(Ys))

assert (len(img_names) > 0), "No image has enough valid data records for regression"
num_img = len(img_names)


#### linear regression for each image ####
img_slopes = np.zeros((num_img, num_ch), dtype=float)
img_intercepts = np.zeros((num_img, num_ch), dtype=float)
img_r_squareds = np.zeros((num_img, num_ch), dtype=float)
for img_idx in range(num_img):
    Xs, Ys = img_Xs[img_idx], img_Ys[img_idx]
    for ch_idx in range(num_ch):

        X = Xs[:, ch_idx].reshape(-1, 1)
        # X = np.log2(X)
        Y = np.power(Ys[:, ch_idx], 1/gamma[ch_idx])
        # Y = np.log2(Y)

        reg = LinearRegression().fit(X, Y)

        img_slopes[img_idx, ch_idx] = reg.coef_[0]
        img_intercepts[img_idx, ch_idx] = reg.intercept_
        img_r_squareds[img_idx, ch_idx] = reg.score(X, Y)

## negative slope / intercept -> NaN after sqrt
with np.errstate(invalid='ignore'):
    img_noise_gains = np.sqrt(img_slopes)
    img_sigma_reads = np.sqrt(img_intercepts)

print()
for img_idx, img_name in enumerate(img_names):
    g, s, r2 = img_noise_gains[img_idx], img_sigma_reads[img_idx], img_r_squareds[img_idx]
    print(f"[{img_name}]")
    print(f"    noise_gains = {g[0]: .8f},{g[1]: .8f},{g[2]: .8f}")
    print(f"    sigma_reads = {s[0]: .5e},{s[1]: .5e},{s[2]: .5e}")
    print(f"    R^2         = {r2[0]: .4f},{r2[1]: .4f},{r2[2]: .4f}")
print()

## points with a negative normalized mean: block mean below the offset b of Eq. 8 (kept in the regressions)
print(f"negative normalized means (mean - b < 0), b_RGB = {expsr2dv_biases}:")
for ch_idx, ch_name in enumerate(['R', 'G', 'B']):
    num_pts = sum(Xs.shape[0] for Xs in img_Xs)
    neg = [(img_names[i], int(np.sum(img_Xs[i][:, ch_idx] < 0))) for i in range(num_img)]
    neg = [(name, n) for name, n in neg if n > 0]
    print(f"    {ch_name}: {sum(n for _, n in neg)} of {num_pts} points, in {len(neg)} of {num_img} conditions "
          + (", ".join(f"{name[:-4]} ({n})" for name, n in neg) if neg else ""))
print()

#### viz ####
if (viz_result):
    cmap = plt.get_cmap('tab10' if num_img <= 10 else 'tab20' if num_img <= 20 else 'turbo')
    img_colors = [cmap(i if num_img <= 20 else i / max(num_img - 1, 1)) for i in range(num_img)]
    fontsize = 18

    for ch_idx in range(num_ch):
        # ch_idx = 1 # debug
        plt.figure(dpi=200, figsize=(9.6, 8.0))
        ax = plt.gca()
        plt.title(f'{color_chs[ch_idx]}', fontsize=fontsize)

        scatter_handles = []
        for img_idx in range(num_img):
            X = img_Xs[img_idx][:, ch_idx]
            Y = np.power(img_Ys[img_idx][:, ch_idx], 1/gamma[ch_idx])
            color = img_colors[img_idx]

            _, ISO_dB, t_ms = img_names[img_idx][:-4].split('_')[1::2]
            label = f"({int(ISO_dB)}, {int(t_ms)}), {img_r_squareds[img_idx, ch_idx]:.4f}"
            scatter_handles.append(plt.scatter(X, Y, s=3*fontsize, color=color, label=label))

            X_line = np.array([X.min(), X.max()])
            plt.plot(
                X_line,
                img_slopes[img_idx, ch_idx] * X_line + img_intercepts[img_idx, ch_idx],
                color=color
            )

        # plt.ylim([0, 8e-8])
        plt.xlabel("normalized DV mean [DV]", fontsize=fontsize)
        plt.ylabel("normalized DV variance [DV$^2$]", fontsize=fontsize)
        plt.xticks(fontsize=fontsize)
        plt.yticks(fontsize=fontsize)
        # plt.yaxis.offsetText.set_fontsize(fontsize)
        ## split legend into two boxes: first half at top-left, rest at bottom-right
        num_leg1 = (num_img + 1) // 2 # 7 for 13 images
        leg_kwargs = dict(
            title=r"(gain [dB], t [ms]), R$^2$",
            title_fontsize=fontsize * 1.0, fontsize=fontsize * 1.0,
            handlelength=1.0,  # width of the marker area (default 2.0); dot sits in its center
            handletextpad=0.3, # gap between marker area and text (default 0.8)
        )
        leg1 = ax.legend(handles=scatter_handles[:num_leg1], loc='upper left', **leg_kwargs)
        ax.add_artist(leg1) # keep the first legend when the second one is created
        if (num_img > num_leg1):
            ax.legend(handles=scatter_handles[num_leg1:], loc='lower right', **leg_kwargs)
        
        plt.tight_layout()
        plt.show(block=False)

plt.show(block=True)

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
