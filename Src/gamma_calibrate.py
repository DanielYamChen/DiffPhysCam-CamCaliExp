#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate gamma value in the camera response function (CRF) (color and exposure function) with exposure times, aperture numbers, and ISOs

@author: Bo-Hsun Chen
"""

import argparse
import numpy as np
from scipy import stats
import glob
import os
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


###########################
#### Static parameters ####
###########################
## Paths
img_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/EXPSR_PNG/"
real_index_mask_path = "./real_index_mask.txt"

num_area = 120
color_chs = ['Red', 'Green', 'Blue']
num_ch = len(color_chs)

#########################
#### Parse arguments ####
#########################
parser = argparse.ArgumentParser(description='gamma_calibrate')
parser.add_argument('--expsr_option', type=str, choices=['expsr_time', 'aprtr_num', 'ISO'],
                    default=None, help='camera setting varied for gamma calibration')
parser.add_argument('--viz_slope_plots', action='store_true', help='visualize slope plots')
parser.add_argument('--viz_slope_hists', action='store_true', help='visualize slope histograms')

args = parser.parse_args()
expsr_option = args.expsr_option # "expsr_time", "aprtr_num", or "ISO" 
viz_slope_plots = args.viz_slope_plots
viz_slope_hists = args.viz_slope_hists

# expsr_option = "expsr_time"
# viz_slope_plots = True
# viz_slope_hists = True

def append_curve_r_squared(ch_r_squared, ch_idx, x_axis, y_axis):
    """Compute R^2 for one full log-log exposure-response curve.

    Each curve corresponds to a single patch, channel, and fixed set of the
    other camera settings. R^2 is NOT calculated from two-point differences
    or from the histogram of gamma slopes.
    """
    valid = np.isfinite(x_axis) & np.isfinite(y_axis)
    x = np.asarray(x_axis)[valid]
    y = np.asarray(y_axis)[valid]
    if x.size < 3 or np.unique(x).size < 3 or np.ptp(y) <= 0:
        return
    regression = stats.linregress(x, y)
    if np.isfinite(regression.rvalue):
        ch_r_squared[ch_idx].append(regression.rvalue ** 2)


def print_r_squared_summary(ch_r_squared, condition):
    """Report unweighted descriptive statistics across complete curves."""
    print(f"\nR^2 for full log-log curves ({condition}):")
    for ch_idx, color in enumerate(color_chs):
        r2 = np.asarray(ch_r_squared[ch_idx], dtype=float)
        if r2.size == 0:
            print(f"{color}: no valid curves with at least three observations")
            continue
        std = np.std(r2, ddof=1) if r2.size > 1 else float('nan')
        print(f"{color}: mean R^2 = {np.mean(r2):.4f}, "
              f"median R^2 = {np.median(r2):.4f}, "
              f"STD = {std:.4f}, n_curves = {r2.size}")


######################
######## MAIN ########
######################

## Read the mask mapping
area_px_mapping = np.loadtxt(real_index_mask_path, dtype=int, delimiter=',')

#### build the experiment record table
img_paths = glob.glob(os.path.join(img_dir, "*.png"))
img_paths.sort()

expsr_times = set() # [ms]
ISOs = set() # [dB]
aprtr_nums = set() # [1/1]

records = list()
img_path_table = dict()

for img_path in img_paths:
# img_path = img_paths[123] # debug
    
    img_name = img_path.split(os.sep)[-1]
    aprtr_num, ISO, expsr_time = img_name[:-4].split('_')[1::2]
    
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
    img_path_table[aprtr_num, ISO, expsr_time] = img_path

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
if (expsr_option == "expsr_time"):
    param_sets = list()
    for i in range(len(aprtr_nums)):
        for j in range(len(ISOs)):
            param_sets.append([aprtr_nums[i], ISOs[j], np.sum(record_table[i, j, :])])

    param_sets.sort(reverse=True, key=lambda x: x[2])

    ch_slopes = [np.array([], dtype=float) for _ in range(num_ch)] # [ln(pixel_value) / stop]
    ch_r_squared = [[] for _ in range(num_ch)]
    
    for param_set_idx in range(len(param_sets)):
    # for param_set_idx in [4]: # debug
        
        if (param_sets[param_set_idx][2] < 2):
            break
        
        else:
            aprtr_num = param_sets[param_set_idx][0]
            ISO = param_sets[param_set_idx][1]
            
            expsr_time_idxs = np.argwhere(record_table[aprtr_nums.index(aprtr_num), ISOs.index(ISO), :] == True)
            expsr_time_idxs = expsr_time_idxs.reshape(-1)
            
            # area_RGB_means = dict() # key: [ch, area_idx, expsr_time]
            area_RGB_means = np.zeros((num_ch, num_area, len(expsr_time_idxs)), dtype=float)
            area_expsr_STDs = np.copy(area_RGB_means)
            
            for expsr_time_idx_idx in range(len(expsr_time_idxs)):
            # for expsr_time_idx in [expsr_time_idxs[3]]: # debug
                
                expsr_time_idx = expsr_time_idxs[expsr_time_idx_idx]
                
                ## Get photo
                expsr_time = expsr_times[expsr_time_idx]
                img_path = img_path_table[aprtr_num, ISO, expsr_time]
                img_flat = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
                img_flat = img_flat.astype(float).reshape(-1, 3) / np.iinfo(img_flat.dtype).max
                
                ## Calculate RGB mean values for each area
                for area_ID_idx in range(num_area):
                # for area_ID_idx in [1]: # debug
                    area_ID = area_ID_idx + 1
                    px_idxs = area_px_mapping[area_px_mapping[:, 0] == area_ID, 1]
                    for ch_idx in range(num_ch):
                        area_RGB_means[ch_idx, area_ID_idx, expsr_time_idx_idx] = np.mean(img_flat[px_idxs, ch_idx])
                        area_expsr_STDs[ch_idx, area_ID_idx, expsr_time_idx_idx] = np.std(np.log(img_flat[px_idxs, ch_idx]))
            
            #### visualize statistic results ####
            ## build x-axis array
            x_axis = np.array(expsr_times)[expsr_time_idxs]
            x_axis = np.log2(x_axis)
            
            ## build y-axis arrays and collect channel slopes
            
            for ch_idx in range(num_ch):
                if (viz_slope_plots):
                    plt.figure(dpi=200)
                    
                for area_ID_idx in range(0, num_area, 1):
                # for area_ID_idx in range(num_area): # debug
                    
                    y_axis = np.copy(area_RGB_means[ch_idx, area_ID_idx, :])
                    # y_axis = np.log(y_axis / (1.0 - y_axis)) # sigmoid relationship?
                    # Nonpositive normalized digital values cannot be log-transformed.
                    # They are set to NaN and excluded from regression.
                    y_axis = np.where(y_axis > 0, y_axis, np.nan)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        y_axis = np.log2(y_axis) # gamma relationship?
                    append_curve_r_squared(ch_r_squared, ch_idx, x_axis, y_axis)
                    
                    # y_axis = np.copy(area_expsr_STDs[ch_idx, area_ID_idx, :])
                    
                    if (viz_slope_plots): # viz
                        plt.plot(x_axis, y_axis)
                        # plt.plot(np.log(x_axis), y_axis)
                    
                    slopes = np.divide(np.diff(y_axis), np.diff(x_axis))
                    ch_slopes[ch_idx] = np.append(ch_slopes[ch_idx], slopes)
                
                if (viz_slope_plots):
                    plt.xlabel(r"$\log_2$(exposure time) [ms]", fontsize=14)
                    plt.ylabel(r"$\log_2$(digital value)", fontsize=14)
                    plt.xlim((3.5, 12.5))
                    plt.ylim((-6.5, 0.5))
                    plt.yticks(fontsize=14)
                    plt.xticks(fontsize=14)
                    plt.title(f'{color_chs[ch_idx]}, N = {aprtr_num}, ISO = {ISO} dB', fontsize=14)
                    plt.show(block=False)


    print_r_squared_summary(ch_r_squared, expsr_option)

    distr_bins = np.arange(0, 1.10, 0.05)
    ch_slope_means = []
    ch_slope_CIs = [] # 95-percent confidence intervals of the means, (lower, upper)
    print("gamma of (R, G, B):")
    for ch_idx in range(num_ch):
        
        if (viz_slope_hists):
            plt.figure(dpi=200)
            plt.title(f'{color_chs[ch_idx]}, exposure time variation', fontsize=14)
            plt.hist(ch_slopes[ch_idx], bins=distr_bins)
            plt.yticks(fontsize=14)
            plt.xticks(fontsize=14)
            plt.xlabel("slope", fontsize=14)
            plt.ylabel("number of line segments", fontsize=14)
            plt.show(block=False)
        
        distr_nums = np.histogram(ch_slopes[ch_idx], bins=distr_bins)[0]
        distr_means = np.histogram(ch_slopes[ch_idx], bins=distr_bins, weights=ch_slopes[ch_idx])[0] / (distr_nums + 1e-12)

        ## ignore the first group and pick the first two largest groups to get the averaged slope
        x = np.argsort(distr_nums[1:])[::-1][:2] + 1
        ch_slope_means.append(np.dot(distr_means[x], distr_nums[x]) / np.sum(distr_nums[x]))
        
        ## Descriptive, naive t interval for selected local slopes (retained from original).
        ## WARNING: neighboring slopes share exposure measurements; this interval
        ## assumes independent slopes and may severely underestimate uncertainty.
        ## It is NOT a valid clustered/curve-level 95-percent confidence interval.
        ## (same bin-membership rule as np.histogram: [lo, hi), last bin closed on the right)
        slopes = ch_slopes[ch_idx]
        bin_ids = np.digitize(slopes, distr_bins) - 1
        bin_ids[slopes == distr_bins[-1]] = len(distr_bins) - 2
        sel_slopes = slopes[np.isin(bin_ids, x)]
        n_sel = sel_slopes.size
        sem = np.std(sel_slopes, ddof=1) / np.sqrt(n_sel)
        half_width = stats.t.ppf(0.975, df=n_sel - 1) * sem
        ch_slope_CIs.append((ch_slope_means[ch_idx] - half_width, ch_slope_means[ch_idx] + half_width))

        print(f"{color_chs[ch_idx]}: {ch_slope_means[ch_idx]: .4f} "
              f"(95-percent CI: [{ch_slope_CIs[ch_idx][0]: .4f}, {ch_slope_CIs[ch_idx][1]: .4f}], ±{half_width:.4f}, n = {n_sel})")

###########################################################
#### calibrate function of exposure to aperture number ####
###########################################################
elif (expsr_option == "aprtr_num"):
    param_sets = list()
    for i in range(len(ISOs)):
        for j in range(len(expsr_times)):
            param_sets.append([np.sum(record_table[:, i, j]), ISOs[i], expsr_times[j]])

    param_sets.sort(reverse=True, key=lambda x: x[0])

    ch_slopes = [np.array([], dtype=float) for _ in range(num_ch)] # [ln(pixel_value) / stop]
    ch_r_squared = [[] for _ in range(num_ch)]
    # for param_set_idx in range(len(param_sets)):
    for param_set_idx in [6]: # test
        if (param_sets[param_set_idx][0] < 2):
            break
        
        else:
            ISO = param_sets[param_set_idx][1]
            expsr_time = param_sets[param_set_idx][2]
            
            aprtr_num_idxs = np.argwhere(record_table[:, ISOs.index(ISO), expsr_times.index(expsr_time)] == True)
            aprtr_num_idxs = aprtr_num_idxs.reshape(-1)
            
            ## calculate area color means for each image
            # area_RGB_means = dict() # key: [ch, area_idx, expsr_time]
            area_RGB_means = np.zeros((num_ch, num_area, len(aprtr_num_idxs)), dtype=float)
            for aprtr_num_idx_idx in range(len(aprtr_num_idxs)):
            # for expsr_time_idx in [expsr_time_idxs[3]]: # test
                aprtr_num_idx = aprtr_num_idxs[aprtr_num_idx_idx]
                
                ## get RAW file path
                aprtr_num = aprtr_nums[aprtr_num_idx]
                img_path = img_path_table[aprtr_num, ISO, expsr_time]
                img_flat = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
                img_flat = img_flat.astype(float).reshape(-1, 3) / np.iinfo(img_flat.dtype).max
                
                ## calculate RGB mean values for each area
                for area_ID_idx in range(num_area):
                # for area_ID_idx in [1]: # debug
                    area_ID = area_ID_idx + 1
                    px_idxs = area_px_mapping[area_px_mapping[:, 0] == area_ID, 1]
                    for ch_idx in range(num_ch):
                        area_RGB_means[ch_idx, area_ID_idx, aprtr_num_idx_idx] = np.mean(img_flat[px_idxs, ch_idx])
            
            #### visualize statistic results
            ## build x-axis array
            x_axis = np.array(aprtr_nums)[aprtr_num_idxs]
            x_axis = 2.0 * np.log2(x_axis)
            
            ## build y-axis arrays
            for ch_idx in range(num_ch):
                if (viz_slope_plots):
                    plt.figure(dpi=200)
                    
                for area_ID_idx in range(num_area):
                # for area_ID_idx in range(num_area): # debug
                    y_axis = np.copy(area_RGB_means[ch_idx, area_ID_idx, :])
                    # y_axis = np.log(y_axis / (1.0 - y_axis)) # sigmoid relationship?
                    # Nonpositive normalized digital values cannot be log-transformed.
                    # They are set to NaN and excluded from regression.
                    y_axis = np.where(y_axis > 0, y_axis, np.nan)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        y_axis = np.log2(y_axis) # gamma relationship?
                    append_curve_r_squared(ch_r_squared, ch_idx, x_axis, y_axis)
                    
                    if (viz_slope_plots):
                        plt.plot(x_axis, y_axis)
                        # plt.plot(np.log(np.log2(x_axis)), y_axis)
                
                    slopes = - np.divide(np.diff(y_axis), np.diff(x_axis))
                    ch_slopes[ch_idx] = np.append(ch_slopes[ch_idx], slopes)
                
                if (viz_slope_plots):
                    plt.xlabel(r"$\log_2$(aperture number$^2$) [1/1]", fontsize=14)
                    plt.ylabel(r"$\log_2$(digital value)", fontsize=14)
                    plt.yticks(fontsize=14)
                    plt.xticks(fontsize=14)
                    # plt.xlim((1, 6.5))
                    # plt.ylim((-6.5, 0.5))
                    plt.title(f'{color_chs[ch_idx]}, ISO = {ISO} dB, expsr_time = {expsr_time} ms', fontsize=14)
                    plt.show(block=False)

    print_r_squared_summary(ch_r_squared, expsr_option)

    distr_bins = np.arange(0, 1.05, 0.05)
    ch_slope_means = []
    print("gamma of (R, G, B):")
    for ch_idx in range(num_ch):
        if (viz_slope_hists):
            plt.hist(ch_slopes[ch_idx], bins=distr_bins)
            plt.show(block=False)
        
        distr_nums = np.histogram(ch_slopes[ch_idx], bins=distr_bins)[0]
        distr_means = np.histogram(ch_slopes[ch_idx], bins=distr_bins, weights=ch_slopes[ch_idx])[0] / (distr_nums + 1e-12)

        ## ignore the first two groups to get the averaged slope
        # x = np.argsort(distr_nums[1:])[::-1][:2] + 1
        x = np.arange(7, 20)
        ch_slope_means.append(np.dot(distr_means[x], distr_nums[x]) / np.sum(distr_nums[x]))
        
        print(f"{ch_slope_means[ch_idx]: .4f}")


###############################################
#### calibrate function of exposure to ISO ####
###############################################
elif (expsr_option == "ISO"):
    param_sets = list()
    for i in range(len(aprtr_nums)):
        for j in range(len(expsr_times)):
            param_sets.append([aprtr_nums[i], np.sum(record_table[i, :, j]), expsr_times[j]])

    param_sets.sort(reverse=True, key=lambda x: x[1])

    ch_slopes = [np.array([], dtype=float) for _ in range(num_ch)] # [ln(pixel_value) / stop]
    ch_r_squared = [[] for _ in range(num_ch)]
    for param_set_idx in range(len(param_sets)):
    # for param_set_idx in [1]: # test
        if (param_sets[param_set_idx][1] < 2):
            break
        
        else:
            aprtr_num = param_sets[param_set_idx][0]
            expsr_time = param_sets[param_set_idx][2]
            
            ISO_idxs = np.argwhere(record_table[aprtr_nums.index(aprtr_num), :, expsr_times.index(expsr_time)] == True)
            ISO_idxs = ISO_idxs.reshape(-1)
            
            # area_RGB_means = dict() # key: [ch, area_idx, expsr_time]
            area_RGB_means = np.zeros((num_ch, num_area, len(ISO_idxs)), dtype=float)
            area_expsr_STDs = np.copy(area_RGB_means)
            for ISO_idx_idx in range(len(ISO_idxs)):
            # for expsr_time_idx in [expsr_time_idxs[3]]: # debug
                ISO_idx = ISO_idxs[ISO_idx_idx]
                
                ## get RAW file path
                ISO = ISOs[ISO_idx]
                img_path = img_path_table[aprtr_num, ISO, expsr_time]
                img_flat = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
                img_flat = img_flat.astype(float).reshape(-1, 3) / np.iinfo(img_flat.dtype).max
                
                ## calculate RGB mean values for each area
                for area_ID_idx in range(num_area):
                # for area_ID_idx in [1]: # debug
                    area_ID = area_ID_idx + 1
                    px_idxs = area_px_mapping[area_px_mapping[:, 0] == area_ID, 1]
                    for ch_idx in range(num_ch):
                        area_RGB_means[ch_idx, area_ID_idx, ISO_idx_idx] = np.mean(img_flat[px_idxs, ch_idx])
                        area_expsr_STDs[ch_idx, area_ID_idx, ISO_idx_idx] = np.std(img_flat[px_idxs, ch_idx])
            
            #### visualize statistic results
            ## build x-axis array
            x_axis = np.array(ISOs)[ISO_idxs]
            x_axis = np.power(10, (x_axis / 20.0))
            x_axis = np.log2(x_axis)
            
            ## build y-axis arrays
            for ch_idx in range(num_ch):
                if (viz_slope_plots):
                    plt.figure(dpi=200)
                    
                for area_ID_idx in range(num_area):
                # for area_ID_idx in range(num_area): # test
                    y_axis = np.copy(area_RGB_means[ch_idx, area_ID_idx, :])
                    # y_axis = np.log(y_axis / (1.0 - y_axis)) # sigmoid relationship?
                    # Nonpositive normalized digital values cannot be log-transformed.
                    # They are set to NaN and excluded from regression.
                    y_axis = np.where(y_axis > 0, y_axis, np.nan)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        y_axis = np.log2(y_axis) # gamma relationship?
                    append_curve_r_squared(ch_r_squared, ch_idx, x_axis, y_axis)
                    
                    # y_axis = np.copy(area_expsr_STDs[ch_idx, area_ID_idx, :])
                    # y_axis = np.log(y_axis)
                    if (viz_slope_plots):
                        plt.plot(x_axis, y_axis)
                        # plt.plot(np.log(np.log2(x_axis)), y_axis)
                        
                    slopes = np.divide(np.diff(y_axis), np.diff(x_axis))
                    ch_slopes[ch_idx] = np.append(ch_slopes[ch_idx], slopes)
                
                if (viz_slope_plots):
                    # plt.xlim((-0.5, 6.5))
                    # plt.ylim((-5.5, 0.5))
                    plt.xlabel(r"$\log_2$(ISO_times) [x 1/1]", fontsize=14)
                    plt.ylabel(r"$\log_2$(digital value)", fontsize=14)
                    plt.yticks(fontsize=14)
                    plt.xticks(fontsize=14)
                    plt.title(f'{color_chs[ch_idx]}, aperture_num = {aprtr_num}, expsr_time = {expsr_time} ms', fontsize=14)
                    plt.show(block=False)

    print_r_squared_summary(ch_r_squared, expsr_option)

    distr_bins = np.arange(0, 1.10, 0.05)
    ch_slope_means = []
    ch_slope_CIs = [] # 95-percent confidence intervals of the means, (lower, upper)
    print("gamma of (R, G, B):")
    for ch_idx in range(num_ch):
        if (viz_slope_hists):
            plt.figure(dpi=200)
            plt.title(f'{color_chs[ch_idx]}, ISO variation')
            plt.hist(ch_slopes[ch_idx], bins=distr_bins)
            plt.yticks(fontsize=14)
            plt.xticks(fontsize=14)
            plt.xlabel("slope", fontsize=14)
            plt.ylabel("number of line segments", fontsize=14)
            plt.show(block=False)
        
        distr_nums = np.histogram(ch_slopes[ch_idx], bins=distr_bins)[0]
        distr_means = np.histogram(ch_slopes[ch_idx], bins=distr_bins, weights=ch_slopes[ch_idx])[0] / (distr_nums + 1e-12)

        ## ignore the first two groups to get the averaged slope
        x = np.argsort(distr_nums[1:])[::-1][:2] + 1
        # x = np.arange(7, 20)
        ch_slope_means.append(np.dot(distr_means[x], distr_nums[x]) / np.sum(distr_nums[x]))

        ## 95-percent confidence interval of the mean, using the slopes falling in the selected bins
        ## (same bin-membership rule as np.histogram: [lo, hi), last bin closed on the right)
        slopes = ch_slopes[ch_idx]
        bin_ids = np.digitize(slopes, distr_bins) - 1
        bin_ids[slopes == distr_bins[-1]] = len(distr_bins) - 2
        sel_slopes = slopes[np.isin(bin_ids, x)]
        n_sel = sel_slopes.size
        sem = np.std(sel_slopes, ddof=1) / np.sqrt(n_sel)
        half_width = stats.t.ppf(0.975, df=n_sel - 1) * sem
        ch_slope_CIs.append((ch_slope_means[ch_idx] - half_width, ch_slope_means[ch_idx] + half_width))

        print(f"{color_chs[ch_idx]}: {ch_slope_means[ch_idx]: .4f} "
              f"(95-percent CI: [{ch_slope_CIs[ch_idx][0]: .4f}, {ch_slope_CIs[ch_idx][1]: .4f}], ±{half_width:.4f}, n = {n_sel})")

plt.show(block=True)




