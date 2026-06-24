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
from sklearn.linear_model import LinearRegression
from math import pi
import json

'''
x = (j - (img_w - 1)/2) / img_w * L;
y = (i - (img_h - 1) / 2) / img_w * L;
        
Out_ij = In_ij * (1 - G_vignet * (1 - cos(atan(sqrt(x^2 + y^2) / f))^4))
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

args = parser.parse_args()
viz_result = args.viz_result

# viz_result = True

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

theta = theta.reshape(-1)

# for i in range(img_h):
#     for j in range(img_w):
#         x = (j - (img_w - 1)/2.0) * (sensor_width / img_w)
#         y = (i - (img_h - 1)/2.0) * (sensor_width / img_w)
#         cos_theta[i, j] = np.cos(np.arctan(np.sqrt(x**2 + y**2) / focal_length))

## read all imgs and calculate vignetting w.r.t. \cos(\theta) relationship
img_avg = []
for png_path in png_paths:
# for png_path in [png_paths[0]]: # test
    
    # print(png_path.split(os.sep)[-1])
    
    img = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / 65535.0 # convert to gray and 1.0 
    
    img = img.reshape(-1)
    # img = img[img_h//2, :].reshape(-1)
    
    # ignore outlier points if larger than center pixel's intensity
    cntr_idx = np.argmin(np.abs(theta))
    indices_to_ignore = (img > img[cntr_idx] + tol)
    # print(f'sum(indices_to_del): {np.sum(indices_to_del)}')
    # theta = np.delete(theta, indices_to_del)
    # img = np.delete(img, indices_to_del)
    img[indices_to_ignore] = np.nan
    
    ## align the center intensity to 1.0
    img = img + (1.0 - img[cntr_idx])
    
    ## collect data
    img_avg.append(img)
    
    ## viz
    ## sort the arrays according to theta and plot
    # plt.plot(np.sort(theta), [x for _, x in sorted(zip(theta, img))])
    # plt.scatter(theta.reshape(-1), img[int(img_h/2), :].reshape(-1))

img_avg = np.vstack(img_avg)
img_avg = np.nanmean(img_avg, axis=0)

## remove NaN values
indices_to_del = np.isnan(img_avg)
theta = np.delete(theta, indices_to_del)
img_avg = np.delete(img_avg, indices_to_del)

## viz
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

reg = LinearRegression(fit_intercept=True).fit(X, Y)
print(f"G_vignet = {reg.coef_[0]:.6f}")
print(f"R^2 = {reg.score(X, Y):.6f}")
rmse = np.sqrt(np.mean((Y - reg.coef_[0] * X.reshape(-1)) ** 2))
print(f"RMSE: {rmse:.6f}")

# plt.figure(dpi=200)
# plt.plot(theta, X)
# plt.show(block=False)

if (viz_result):
	plt.figure(dpi=200)
	plt.scatter(theta * 180/pi, Y, s=1)
	plt.plot(theta * 180/pi, reg.coef_[0] * X, color='black')
	plt.xlabel("ray angle [deg]", fontsize=18)
	plt.ylabel("intensity falloff ratio", fontsize=18)
	plt.xticks(fontsize=18)
	plt.yticks(fontsize=18)
	plt.show(block=False)

plt.show(block=True)

    