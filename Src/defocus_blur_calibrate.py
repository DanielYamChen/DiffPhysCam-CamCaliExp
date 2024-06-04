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
import scipy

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


def FastDFT(signal_intensity, pixel_locations):
    """
    Perform a fast discrete Fourier transform on a signal with non-uniform sampling rate.

    Parameters:
    - signal_intensity: 1D numpy array of relative pixel intensity
    - pixel_locations: 1D numpy array of pixel locations in millimeters

    Returns:
    - magnitude: 1D numpy array of the magnitude of the Fourier transform
    - frequency: 1D numpy array of the frequency values in cycles per millimeter
    """
    # Ensure input arrays are numpy arrays
    signal_intensity = np.array(signal_intensity)
    pixel_locations = np.array(pixel_locations)
    
    # Check if input arrays have the same length
    if signal_intensity.shape != pixel_locations.shape:
        raise ValueError("Input arrays must have the same length")
    
    # Compute the DFT using numpy's FFT function
    fft_result = np.fft.fft(signal_intensity)
    
    # Compute the corresponding frequencies
    num_points = len(signal_intensity)
    sample_spacing = np.mean(np.diff(pixel_locations))
    frequency = np.fft.fftfreq(num_points, d=sample_spacing)
    
    # Compute the magnitude of the FFT result
    magnitude = np.abs(fft_result)
    
    # Sort the frequency and magnitude arrays to ensure symmetry around x=0
    indices = np.argsort(frequency)
    frequency = frequency[indices]
    magnitude = magnitude[indices]
    
    # Return the magnitude and frequency arrays
    return magnitude, frequency


###########################
#### Function set ends ####
###########################

#### static parameters ####
img_dir = "../Data/BLUR_PNG/"

focus_dists = [150, 300, 600, 1000, 1500, 2000] # [mm]
depths = [150, 300, 600, 1000, 1500, 2000] # [mm]
end_pnts_list = [[-35, 35], [-20, 20], [-10, 10], [-7.5,7.5], [-6, 6], [-5, 5]]

#### calibrate pixel to actual length mapping
pntAs = [[0, 0], [320, 927], [703, 827], [828, 805], [904, 768], [938, 762]] # [px]
pntBs = [[np.inf, np.inf], [1732, 940], [1365, 828], [1212, 808], [1157, 772], [1123, 763]] # [px]
card_w = 225 # [mm]
px_to_lengths = np.linalg.norm(np.array(pntBs) - np.array(pntAs), ord=2, axis=1)
px_to_lengths = card_w / px_to_lengths # [mm/px]

## get the value for d = 150 mm by linear extrapolation y = a * x + b
#plt.plot(depths[1:], px_to_lengths[1:]) # check
a, b, r_value, _, _ = scipy.stats.linregress(depths[1:], px_to_lengths[1:])
# print(f'linear regress. R^2: {r_value**2:.4f}')
px_to_lengths[0] = a * depths[0] + b


#### calibrate defocus blur
# for focus_dist_idx in range(len(focus_dists)):
for focus_dist_idx in [5]: # test
    plt.figure(dpi=150)
    
    for depth_idx in range(len(depths)):
    # for depth_idx in [5]: # test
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
            x_coord = np.arange(img_w, dtype=float) * px_to_lengths[depth_idx]
            y_coord = img[row_idx, :]
            y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
            
            ## align plots to the point around y = 0.5 to x = 0.5
            middle_idx = img_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
            shift = img_w // 2 - middle_idx
            y_coord = ShiftArray(y_coord, shift)
            img[row_idx, :] = y_coord
            
            # plt.plot(x_coord, y_coord)
        
        y_coord = np.nanmean(img, axis=0)
        
        middle_idx = img_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
        x_coord -= x_coord[middle_idx]
        
        # shift = img_w // 2 - middle_idx
        # y_coord = ShiftArray(y_coord, shift)
        
        # y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
        
        ## cut signals outside of x-range
        x_min_idx = np.argmax(x_coord > end_pnts_list[focus_dist_idx][0]) - 1
        x_max_idx = np.argmin(x_coord < end_pnts_list[focus_dist_idx][1])
        y_coord = y_coord[x_min_idx : x_max_idx + 1]
        x_coord = x_coord[x_min_idx : x_max_idx + 1]
        
        ## normalize y-axis to 0 to 1 again
        y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
        
        
        ## Find 90% and 10% positions in [mm]
        y_90_idx = np.argmax(y_coord <= 0.9)
        # print(f"{y_coord[y_90_idx]:.4f} , {y_coord[y_90_idx + 1]:.4f}")
        x_90 = np.interp(0.9, y_coord[y_90_idx-1 : y_90_idx+1], x_coord[y_90_idx-1 : y_90_idx+1]) # [mm]
        
        y_10_idx = np.argmax(y_coord <= 0.1)
        # print(f"{y_coord[y_10_idx-1]:.4f} , {y_coord[y_10_idx]:.4f}")
        x_10 = np.interp(0.1, y_coord[y_10_idx-1 : y_10_idx+1], x_coord[y_10_idx-1 : y_10_idx+1]) # [mm]
        
        print(f'{(x_10 - x_90):.4f}')
        
        # plt.scatter(x_coord, y_coord,s=10)        
        plt.plot(x_coord, y_coord, label=f"d={depth} mm")
        
        # Y, X = FastDFT(y_coord, x_coord)
        # Y = (Y - np.min(Y)) / (np.max(Y) - np.min(Y))
        # plt.plot(X, Y, label=f"d={depth} mm")
        
        
        
    plt.xlim(end_pnts_list[focus_dist_idx])
    # plt.xlim([-6, 6])
    plt.title(f'U = {focus_dist} mm')
    
    plt.xlabel('aligned pixel position [mm]')
    plt.ylabel('relative intensity')
    
    # plt.xlabel('spacial frequency [cycle/mm]')
    # plt.ylabel('magnitude')
    
    plt.legend()
    plt.show()
 
        

