#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate color and exposure functions with exposure times, aperture numbers,

and ISOs

@author: Bo-Hsun Chen
"""

import numpy as np
import glob
import os
import rawpy
import cv2
import matplotlib.pyplot as plt

#### static parameters ####
raw_dir = "../Data/EXPSR_RAW/"
num_area = 120
color_chs = ['Red', 'Green', 'Blue']
num_ch = len(color_chs)

#### read the mask mapping
area_px_mapping = np.loadtxt("index_mask.txt", dtype=int, delimiter=',')


#### build the experiment record table
raw_paths = glob.glob(os.path.join(raw_dir, "*.raw"))
raw_paths.sort()

expsr_times = set() # [ms]
ISOs = set() # [dB]
aprtr_nums = set() # [1/1]

records = list()
raw_path_table = dict()
# raw_path = raw_paths[123] # test
for raw_path in raw_paths:
    raw_name = raw_path.split(os.sep)[-1]
    aprtr_num, ISO, expsr_time = raw_name[:-4].split('_')[1::2]
    
    aprtr_num = int(aprtr_num) / 10.0
    if (aprtr_num == 2.8):
        aprtr_num = 2.828
    elif (aprtr_num == 5.6):
        aprtr_num = 5.657
        
    ISO = int(ISO)
    expsr_time = int(expsr_time)
    
    aprtr_nums.add(aprtr_num)
    ISOs.add(ISO)
    expsr_times.add(expsr_time)
    
    records.append([aprtr_num, ISO, expsr_time])
    raw_path_table[aprtr_num, ISO, expsr_time] = raw_path

aprtr_nums = list(aprtr_nums)
aprtr_nums.sort()
ISOs = list(ISOs)
ISOs.sort()
expsr_times = list(expsr_times)
expsr_times.sort()

record_table = np.zeros((len(aprtr_nums), len(ISOs), len(expsr_times)), dtype=bool)
for record in records:
    record_table[aprtr_nums.index(record[0]), ISOs.index(record[1]), expsr_times.index(record[2])] = True


#########################################################
#### calibrate function of exposure to exposure_time ####
#########################################################

param_sets = list()
for i in range(len(aprtr_nums)):
    for j in range(len(ISOs)):
        param_sets.append([aprtr_nums[i], ISOs[j], np.sum(record_table[i, j, :])])

param_sets.sort(reverse=True, key=lambda x: x[2])

param_set_idx = 9
aprtr_num = param_sets[param_set_idx][0]
ISO = param_sets[param_set_idx][1]

# aprtr_num = aprtr_nums[5]
# ISO = ISOs[0]

expsr_time_idxs = np.argwhere(record_table[aprtr_nums.index(aprtr_num), ISOs.index(ISO), :] == True)
expsr_time_idxs = expsr_time_idxs.reshape(-1)

# area_RGB_means = dict() # key: [ch, area_idx, expsr_time]
area_RGB_means = np.zeros((num_ch, num_area, len(expsr_time_idxs)), dtype=float)
area_expsr_STDs = np.copy(area_RGB_means)
for expsr_time_idx_idx in range(len(expsr_time_idxs)):
# for expsr_time_idx in [expsr_time_idxs[3]]: # test
    expsr_time_idx = expsr_time_idxs[expsr_time_idx_idx]
    
    ## get RAW file path
    expsr_time = expsr_times[expsr_time_idx]
    raw_path = raw_path_table[aprtr_num, ISO, expsr_time]
    raw = rawpy.imread(raw_path)
    img_flat = raw.raw_image
    img_flat = cv2.cvtColor(img_flat, cv2.COLOR_BAYER_RG2BGR).reshape(-1, 3) / 65535.0
    
    ## calculate RGB mean values for each area
    for area_ID_idx in range(num_area):
    # for area_ID_idx in [1]: # test
        area_ID = area_ID_idx + 1
        px_idxs = area_px_mapping[area_px_mapping[:, 0] == area_ID, 1]
        for ch_idx in range(num_ch):
            area_RGB_means[ch_idx, area_ID_idx, expsr_time_idx_idx] = np.mean(img_flat[px_idxs, ch_idx])
            area_expsr_STDs[ch_idx, area_ID_idx, expsr_time_idx_idx] = np.std(np.log(img_flat[px_idxs, ch_idx]))

#### visualize statistic results ####
## build x-axis array
x_axis = np.array(expsr_times)[expsr_time_idxs]

## build y-axis arrays
for ch_idx in range(num_ch):
    plt.figure(dpi=120)
    for area_ID_idx in range(0, num_area, 1):
    # for area_ID_idx in range(num_area): # test
        y_axis = np.copy(area_RGB_means[ch_idx, area_ID_idx, :])
        # y_axis = np.log(y_axis / (1.0 - y_axis)) # sigmoid relationship?
        y_axis = np.log(y_axis) # gamma relationship?
        
        # y_axis = np.copy(area_expsr_STDs[ch_idx, area_ID_idx, :])
        
        plt.plot(np.log2(x_axis), y_axis)
        # plt.plot(np.log(np.log2(x_axis)), y_axis)

    
    plt.xlabel("lg(exposure time) [ms]")
    plt.ylabel("ln(pixel_intensity)")
    plt.xlim((3.5, 12.5))
    plt.ylim((-6.5, 0.5))
    plt.title(f'{color_chs[ch_idx]}, N = {aprtr_num}, ISO = {ISO}')
    plt.show()



###########################################################
#### calibrate function of exposure to aperture number ####
###########################################################
"""
param_sets = list()
for i in range(len(ISOs)):
    for j in range(len(expsr_times)):
        param_sets.append([np.sum(record_table[:, i, j]), ISOs[i], expsr_times[j]])

param_sets.sort(reverse=True, key=lambda x: x[0])


param_set_idx = 2
ISO = param_sets[param_set_idx][1]
expsr_time = param_sets[param_set_idx][2]

# aprtr_num = aprtr_nums[5]
# ISO = ISOs[0]


aprtr_num_idxs = np.argwhere(record_table[:, ISOs.index(ISO), expsr_times.index(expsr_time)] == True)
aprtr_num_idxs = aprtr_num_idxs.reshape(-1)

# area_RGB_means = dict() # key: [ch, area_idx, expsr_time]
area_RGB_means = np.zeros((num_ch, num_area, len(aprtr_num_idxs)), dtype=float)
for aprtr_num_idx_idx in range(len(aprtr_num_idxs)):
# for expsr_time_idx in [expsr_time_idxs[3]]: # test
    aprtr_num_idx = aprtr_num_idxs[aprtr_num_idx_idx]
    
    ## get RAW file path
    aprtr_num = aprtr_nums[aprtr_num_idx]
    raw_path = raw_path_table[aprtr_num, ISO, expsr_time]
    raw = rawpy.imread(raw_path)
    img_flat = raw.raw_image
    img_flat = cv2.cvtColor(img_flat, cv2.COLOR_BAYER_RG2BGR).reshape(-1, 3) / 65535.0
    
    ## calculate RGB mean values for each area
    for area_ID_idx in range(num_area):
    # for area_ID_idx in [1]: # test
        area_ID = area_ID_idx + 1
        px_idxs = area_px_mapping[area_px_mapping[:, 0] == area_ID, 1]
        for ch_idx in range(num_ch):
            area_RGB_means[ch_idx, area_ID_idx, aprtr_num_idx_idx] = np.mean(img_flat[px_idxs, ch_idx])

#### visualize statistic results
## build x-axis array
x_axis = np.array(aprtr_nums)[aprtr_num_idxs]

## build y-axis arrays
for ch_idx in range(num_ch):
    plt.figure(dpi=120)
    for area_ID_idx in range(num_area):
    # for area_ID_idx in range(num_area): # test
        y_axis = np.copy(area_RGB_means[ch_idx, area_ID_idx, :])
        # y_axis = np.log(y_axis / (1.0 - y_axis)) # sigmoid relationship?
        y_axis = np.log(y_axis) # gamma relationship?
        
        plt.plot(2.0 * np.log2(x_axis), y_axis)
        # plt.plot(np.log(np.log2(x_axis)), y_axis)

    plt.xlabel("lg(aperture number^2) [1/1]")
    plt.ylabel("ln(pixel intensity)")
    plt.xlim((1, 6.5))
    plt.ylim((-6.5, 0.5))
    plt.title(f'{color_chs[ch_idx]}, ISO = {ISO},expsr_time = {expsr_time}')
    plt.show()
"""


###############################################
#### calibrate function of exposure to ISO ####
###############################################
"""
param_sets = list()
for i in range(len(aprtr_nums)):
    for j in range(len(expsr_times)):
        param_sets.append([aprtr_nums[i], np.sum(record_table[i, :, j]), expsr_times[j]])

param_sets.sort(reverse=True, key=lambda x: x[1])


param_set_idx = 2
aprtr_num = param_sets[param_set_idx][0]
expsr_time = param_sets[param_set_idx][2]

# aprtr_num = aprtr_nums[5]
# ISO = ISOs[0]


ISO_idxs = np.argwhere(record_table[aprtr_nums.index(aprtr_num), :, expsr_times.index(expsr_time)] == True)
ISO_idxs = ISO_idxs.reshape(-1)

# area_RGB_means = dict() # key: [ch, area_idx, expsr_time]
area_RGB_means = np.zeros((num_ch, num_area, len(ISO_idxs)), dtype=float)
area_expsr_STDs = np.copy(area_RGB_means)
for ISO_idx_idx in range(len(ISO_idxs)):
# for expsr_time_idx in [expsr_time_idxs[3]]: # test
    ISO_idx = ISO_idxs[ISO_idx_idx]
    
    ## get RAW file path
    ISO = ISOs[ISO_idx]
    raw_path = raw_path_table[aprtr_num, ISO, expsr_time]
    raw = rawpy.imread(raw_path)
    img_flat = raw.raw_image
    img_flat = cv2.cvtColor(img_flat, cv2.COLOR_BAYER_RG2BGR).reshape(-1, 3) / 65535.0
    
    ## calculate RGB mean values for each area
    for area_ID_idx in range(num_area):
    # for area_ID_idx in [1]: # test
        area_ID = area_ID_idx + 1
        px_idxs = area_px_mapping[area_px_mapping[:, 0] == area_ID, 1]
        for ch_idx in range(num_ch):
            area_RGB_means[ch_idx, area_ID_idx, ISO_idx_idx] = np.mean(img_flat[px_idxs, ch_idx])
            area_expsr_STDs[ch_idx, area_ID_idx, ISO_idx_idx] = np.std(img_flat[px_idxs, ch_idx])

#### visualize statistic results
## build x-axis array
x_axis = np.array(ISOs)[ISO_idxs]

## build y-axis arrays
for ch_idx in range(num_ch):
    plt.figure(dpi=120)
    for area_ID_idx in range(num_area):
    # for area_ID_idx in range(num_area): # test
        y_axis = np.copy(area_RGB_means[ch_idx, area_ID_idx, :])
        # y_axis = np.log(y_axis / (1.0 - y_axis)) # sigmoid relationship?
        y_axis = np.log(y_axis) # gamma relationship?
        
        # y_axis = np.copy(area_expsr_STDs[ch_idx, area_ID_idx, :])
        # y_axis = np.log(y_axis)
        
        plt.plot(np.log2(np.power(10, (x_axis / 20.0))), y_axis)
        # plt.plot(np.log(np.log2(x_axis)), y_axis)
    plt.xlim((-0.5, 6.5))
    plt.ylim((-5.5, 0.5))
    plt.xlabel("lg(ISO_times) [x 1/1]")
    plt.ylabel("ln(pixel intensity)")
    plt.title(f'{color_chs[ch_idx]}, aperture_num = {aprtr_num}, expsr_time = {expsr_time}')
    plt.show()
"""







