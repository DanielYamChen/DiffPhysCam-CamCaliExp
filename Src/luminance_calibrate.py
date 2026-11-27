#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate luminance in Python code

@author: Bo-Hsun Chen
"""

import glob
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# src_img_dir = "/home/bohsun/UW_Madison/Research/DiffPhysCam_Data/NovelViewSynthesis_Data/SimRealScene01/train_imgs_wo_ground/"
# src_img_dir = "/home/bohsun/UW_Madison/Research/DiffPhysCam_Data/NovelViewSynthesis_Data/SimRealScene01/test_imgs_wo_ground/"
# src_img_dir = "/home/bohsun/UW_Madison/Research/DiffPhysCam_Data/NovelViewSynthesis_Data/SimRealScene01/train_imgs_wo_ground_NoDefocus/"
src_img_dir = "/home/bohsun/UW_Madison/Research/DiffPhysCam_Data/NovelViewSynthesis_Data/SimRealScene01/test_imgs_wo_ground_NoDefocus/"
src_photo_dir = "/home/bohsun/UW_Madison/Research/DiffPhysCam_Data/NovelViewSynthesis_Data/RealScene01/imgs_wo_ground/"

img_paths = glob.glob(src_img_dir + "*.png")
img_paths.sort()
photo_paths = glob.glob(src_photo_dir + "*.png")
photo_paths.sort()

red_ratios = []
green_ratios = []
blue_ratios = []
for img_idx in range(len(img_paths)):
# for img_idx in [5]: # debug
    
    img_name = img_paths[img_idx].split(os.sep)[-1]

    img   = cv2.imread(os.path.join(src_img_dir, img_name), cv2.IMREAD_UNCHANGED)
    photo = cv2.imread(os.path.join(src_photo_dir, img_name), cv2.IMREAD_UNCHANGED)
    
    img   = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    photo = cv2.cvtColor(photo, cv2.COLOR_BGRA2RGBA)

    img   = img.astype(np.float32) / np.iinfo(img.dtype).max
    photo = photo.astype(np.float32) / np.iinfo(photo.dtype).max

    img_red_mean   = np.mean(img[:, :, 0][img[:, :, 3] > 1e-6])
    img_green_mean = np.mean(img[:, :, 1][img[:, :, 3] > 1e-6])
    img_blue_mean  = np.mean(img[:, :, 2][img[:, :, 3] > 1e-6])

    photo_red_mean   = np.mean(photo[:, :, 0][photo[:, :, 3] > 1e-6])
    photo_green_mean = np.mean(photo[:, :, 1][photo[:, :, 3] > 1e-6])
    photo_blue_mean  = np.mean(photo[:, :, 2][photo[:, :, 3] > 1e-6])

    red_ratios.append(photo_red_mean / img_red_mean)
    green_ratios.append(photo_green_mean / img_green_mean)
    blue_ratios.append(photo_blue_mean / img_blue_mean)

print(f"mean red ratio: {np.mean(red_ratios):.6f}")
print(f"mean green ratio: {np.mean(green_ratios):.6f}")
print(f"mean blue ratio: {np.mean(blue_ratios):.6f}")
print(f"mean gray ratio: {0.299 * np.mean(red_ratios) + 0.587 * np.mean(green_ratios) + 0.114 * np.mean(blue_ratios)}")
    