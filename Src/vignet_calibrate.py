#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exposure drop-off calibration of vignetting effect

@author: Bo-Hsun Chen
"""

import argparse
import numpy as np
import glob
import os
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from math import pi
import json

'''
x = (j - (img_w - 1)/2) / img_w * L;
y = (i - (img_h - 1) / 2) / img_w * L;

Out_ij = In_ij * (1 - G_vignet * (1 - cos(atan(sqrt(x^2 + y^2) / f))^4))

method = 'custom' (the original procedure): offset each photo so its center pixel is 1.0, fit
Y = G * X + c by least squares, and keep only G (the intercept c is dropped).

method = 'model' (default), calibration procedure (Eq. 2a, same ratio form as the vignetting layer in cam_model.py):
  1. (optional, --subtract_bias) subtract the per-channel black level b_{R,G,B} (expsr2dv_biases,
     from the exposure calibration) from each photo before converting it to gray
  2. reference I_c = mean over a central patch (--cntr_patch px; 1 = the single center pixel)
  3. drop outlier pixels brighter than I_c + tol
  4. normalize each photo by DIVIDING by I_c: r_ij = (I_ij - b) / (I_c - b); average r over all photos
     (b = 0 unless --subtract_bias)
  5. Y = 1 - r_ij, X = 1 - cos^4(theta_ij), zero-intercept least squares: G = sum(XY) / sum(X^2)
  6. RMSE and R^2 are computed from that same zero-intercept fit;
     R^2 is centered: 1 - SSE / sum((Y - mean(Y))^2)
'''
###########################
#### Static parameters ####
###########################
## Paths
png_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/VIGNET_PNG/"
phys_cam_model_params_path = "../phys_cam_model_params_defocus_gaussian.json" # phys_cam model parameters path

tol = 0.04

## Lens parameters (Arducam LN042 5mm lens)
with open(phys_cam_model_params_path) as json_file:
    cam_params = json.load(json_file)

focal_length = cam_params["focal_length"] * 1000.0 # [mm]
hFOV = cam_params["hFOV"] * pi / 180.0 # [rad]
sensor_width = 2 * focal_length * np.tan(hFOV / 2) # [mm]


#########################
#### Parse arguments ####
#########################
parser = argparse.ArgumentParser(description='vignet_calibrate')
parser.add_argument('--viz_result', action='store_true', help='visualize result')
parser.add_argument('--cntr_patch', type=int, default=1,
                    help='side length [px] of the central patch used as the reference intensity (odd; 1 = single center pixel)')
parser.add_argument('--subtract_bias', action='store_true',
                    help='subtract the per-channel black level (expsr2dv_biases in the camera params JSON) before normalizing')
parser.add_argument('--method', type=str, default='model', choices=['model', 'custom'],
                    help="model: divide by the center value, zero-intercept fit (Eq. 2a); "
                         "custom: offset the center to 1.0, fit with an intercept, then drop the intercept")

args = parser.parse_args()

viz_result = args.viz_result
cntr_patch = args.cntr_patch
subtract_bias = args.subtract_bias
method = args.method

## debug
# viz_result = 1
# cntr_patch = 1
# subtract_bias = 0
# method = 'custom'

assert cntr_patch >= 1 and cntr_patch % 2 == 1, "--cntr_patch must be a positive odd integer"

## per-channel black level, RGB order in the JSON, same units as the photos (16-bit DV / 65535)
b_R, b_G, b_B = cam_params["gain_params"]["expsr2dv_biases"]
G_used = cam_params["gain_params"]["vignet_gain"] # G_vignet used in all downstream experiments
bias_BGR = np.array([b_B, b_G, b_R], dtype=np.float32) # OpenCV loads images in BGR order


######################
######## MAIN ########
######################

## collect all img paths
png_paths = glob.glob(os.path.join(png_dir, "*.png"))
png_paths.sort()

img_h = 1536
img_w = 2048

x = (np.arange(img_w) - (img_w - 1)/2.0) * (sensor_width / img_w)
y = (np.arange(img_h) - (img_h - 1)/2.0) * (sensor_width / img_w)
# y = 0
theta = np.arctan(np.sqrt(x**2 + y[:, np.newaxis]**2) / focal_length) * np.sign(x)
# theta = np.arctan(np.sqrt(x**2 + y**2) / focal_length) * np.sign(x)

theta_corner = np.arctan(np.sqrt(x[0]**2 + y[0]**2) / focal_length) # field angle at the image corner [rad]
theta = theta.reshape(-1)

# for i in range(img_h):
#     for j in range(img_w):
#         x = (j - (img_w - 1)/2.0) * (sensor_width / img_w)
#         y = (i - (img_h - 1)/2.0) * (sensor_width / img_w)
#         cos_theta[i, j] = np.cos(np.arctan(np.sqrt(x**2 + y**2) / focal_length))

## read all imgs and calculate vignetting w.r.t. \cos(\theta) relationship
img_avg = []
cntr_vals = [] # reference intensity I_c of each photo
for png_path in png_paths:
# for png_path in [png_paths[0]]: # test
    
    # print(png_path.split(os.sep)[-1])
    
    img = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
    if subtract_bias:
        img = img.astype(np.float32) / np.iinfo(img.dtype).max - bias_BGR # subtract black level per channel
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float) # convert to gray
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / np.iinfo(img.dtype).max # convert to gray and 1.0

    ## Reference intensity I_c: mean over the central patch
    if (method == 'custom' and cntr_patch == 1):
        cntr_val = img.reshape(-1)[np.argmin(np.abs(theta))] # same center pixel as the original script
    else:
        half = cntr_patch // 2
        cntr_val = np.mean(img[img_h//2 - half : img_h//2 + half + 1, img_w//2 - half : img_w//2 + half + 1])

    cntr_vals.append(cntr_val)
    img = img.reshape(-1)
    # img = img[img_h//2, :].reshape(-1)

    # Ignore outlier points if larger than the center reference intensity
    indices_to_ignore = (img > cntr_val + tol)
    img[indices_to_ignore] = np.nan

    ## Normalize so that the center intensity is 1.0
    if (method == 'model'):
        img = img / cntr_val # ratio form of Eq. 2a: divide
    else:
        img = img + (1.0 - cntr_val) # custom: offset
    
    ## Collect data
    img_avg.append(img)
    
    ## Viz
    ## sort the arrays according to theta and plot
    # plt.plot(np.sort(theta), [x for _, x in sorted(zip(theta, img))])
    # plt.scatter(theta.reshape(-1), img[int(img_h/2), :].reshape(-1))

img_avg = np.vstack(img_avg)
img_avg = np.nanmean(img_avg, axis=0)

## remove NaN values
indices_to_del = np.isnan(img_avg)
theta = np.delete(theta, indices_to_del)
img_avg = np.delete(img_avg, indices_to_del)

## Viz
## sort the arrays according to theta and plot
# plt.plot(np.sort(theta), [x for _, x in sorted(zip(theta, img_avg))])
# plt.show()

img_avg = np.array([x for _, x in sorted(zip(theta, img_avg))])
theta = np.sort(theta)

#### calibration
# data_len = len(theta)//2
# X = theta[data_len:]
X = np.copy(theta)
# Y = img_avg[data_len:]
Y = np.copy(img_avg)
theta = np.copy(X)

X = 1.0 - np.cos(X)**4
X = X.reshape(-1, 1)
Y = 1.0 - Y

# plt.figure(dpi=200)
# plt.plot(X, Y)
# plt.show(block=False)

X = X.reshape(-1)
if (method == 'model'):
    ## Zero-intercept least squares, Y = G * X (Eq. 2a has no intercept)
    G_vignet = np.sum(X * Y) / np.sum(X ** 2)
elif (method == 'custom'):
    ## custom: least squares with an intercept, Y = G * X + c, then drop c
    G_vignet, intercept = np.polyfit(X, Y, 1)

## RMSE and R^2 of the line actually used, Y = G * X
resid = Y - G_vignet * X
rmse = np.sqrt(np.mean(resid ** 2))
r2 = 1.0 - np.sum(resid ** 2) / np.sum((Y - np.mean(Y)) ** 2) # centered R^2
print(f"method: {method}, photos: {len(png_paths)}, pixels used: {len(Y)}, cntr_patch: {cntr_patch} px, "
      f"subtract_bias: {subtract_bias} (b_RGB = {b_R:.6f}, {b_G:.6f}, {b_B:.6f})")
print(f"G_vignet = {G_vignet:.6f}")
if (method == 'custom'):
    print(f"intercept (dropped) = {intercept:.6f}")
print(f"R^2 of Y = G*X (centered) = {r2:.6f}")
print(f"RMSE of Y = G*X: {rmse:.6f}")

## center reference intensity over the photos (the 'custom' offset scales G by roughly this value)
cntr_vals = np.array(cntr_vals)
print(f"center reference I_c over {cntr_vals.size} photos: min {cntr_vals.min():.4f}, max {cntr_vals.max():.4f}, "
      f"mean {cntr_vals.mean():.4f}")

## corner vignetting factor 1 - G * (1 - cos^4(theta_corner)), i.e. rendered / unvignetted intensity at the corner
w_corner = 1.0 - np.cos(theta_corner)**4
print(f"corner: theta = {np.degrees(theta_corner):.3f} deg, 1 - cos^4 = {w_corner:.6f}")
print(f"corner factor, G_used = {G_used:.6f} (params JSON): {1.0 - G_used * w_corner:.4f}")
print(f"corner factor, G_vignet = {G_vignet:.6f} (this fit): {1.0 - G_vignet * w_corner:.4f}")
print(f"difference (G_vignet - G_used) * (1 - cos^4) = {(G_vignet - G_used) * w_corner:+.4f} of the unvignetted value")

# plt.figure(dpi=200)
# plt.plot(theta, X)
# plt.show(block=False)

if (viz_result):
	plt.figure(dpi=200)
	plt.scatter(theta * 180/pi, Y, s=1)
	plt.plot(theta * 180/pi, G_vignet * X, color='black')
	plt.xlabel("ray angle [deg]", fontsize=18)
	plt.ylabel("intensity falloff ratio", fontsize=18)
	plt.xticks(fontsize=18)
	plt.yticks(fontsize=18)
	plt.show(block=False)

plt.show(block=True)

    