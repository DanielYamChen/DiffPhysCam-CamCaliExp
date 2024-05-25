#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate defocus-blur functions with focus distances and depths

@author: Bo-Hsun Chen
"""

import numpy as np
import glob
import os
import rawpy
import cv2
import matplotlib.pyplot as plt

#############################
#### Function set starts ####
#############################

def ShiftArray(arr, shift):
    n = len(arr)
    result = np.full(n, np.nan, dtype=float)
    
    if shift > 0:
        result[shift:] = arr[:-shift]
    
    elif shift < 0:
        result[:shift] = arr[-shift:]
    
    else:
        result = arr
    
    return result

###########################
#### Function set ends ####
###########################

#### static parameters ####
img_dir = "../Data/BLUR_PNG/"

focus_dists = [150, 300, 600, 1000, 1500, 2000] # [mm]
depths = [150, 300, 600, 1000, 1500, 2000] # [mm]

# for focus_dist_idx in range(len(focus_dists)):
for focus_dist_idx in [2]: # test
    plt.figure(dpi=200)
    for depth_idx in range(len(depths)):
    # for depth_idx in [0]: # test
        focus_dist = focus_dists[focus_dist_idx]
        depth = depths[depth_idx]
        
        # read and convert image to GRAY image
        img_name = "U_" + str(focus_dist).zfill(4) + "_d_" + str(depth).zfill(4) + "_crop.png"
        img = cv2.imread(img_dir + img_name, cv2.IMREAD_UNCHANGED)
        img = (img / 65535.0).astype(np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_h, img_w = img.shape
        
        for row_idx in range(img_h):
            
            ## normalize x-axis and y-axis to 0 to 1
            x_coord = np.arange(img_w, dtype=float) / (img_w - 1)
            y_coord = img[row_idx, :]
            y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
            
            ## align plots to the point around y = 0.5 to x = 0.5
            middle_idx = img_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
            shift = img_w // 2 - middle_idx
            y_coord = ShiftArray(y_coord, shift)
            img[row_idx, :] = y_coord
            
            # plt.plot(x_coord, y_coord)
        
        y_coord = np.nanmean(img, axis=0)
        # middle_idx = img_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
        # shift = img_w // 2 - middle_idx
        # y_coord = ShiftArray(y_coord, shift)
        
        # y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
        
        plt.plot(x_coord, y_coord, label=f"U={focus_dist}, d={depth}")
    
    plt.xlim([0.45, 0.55])
    plt.legend()
    plt.show()
        
        

