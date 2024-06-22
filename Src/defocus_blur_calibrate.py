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
# focus_dists = [150, 300, 600, 1000, 1500, 2000] # [mm]
# depths = [150, 300, 600, 1000, 1500, 2000] # [mm]
focus_dists = [150, 300, 600, 1000, 2000] # [mm]
depths = [150, 300, 600, 1000, 2000] # [mm]
actual_dists = [162, 312, 612, 998, 2023] # [mm]
# end_pnts_list = [[-35, 35], [-20, 20], [-10, 10], [-7.5,7.5], [-6, 6], [-5, 5]] # [mm]
end_pnts_list = [[-35, 35], [-15, 15], [-7.5, 7.5], [-6, 6], [-5, 5]] # [mm]
card_w = 225 # [mm]
fig_dpi = 200
fig_font_size = 16

#### arguments ####
viz = True
real_defocus_D = np.zeros((len(depths), len(focus_dists)), dtype=float)
synth_defocus_D = np.zeros((len(depths), len(focus_dists)), dtype=float)
img_dir_dict = {}
img_dir_dict["real"] = "../Data/Real/BLUR_PNG/"
img_dir_dict["synth"] = "../Data/Synth/BLUR_PNG/Round3/"

# for cond in ["synth", "real"]:
for cond in ["synth"]: # test

    img_dir = img_dir_dict[cond]
    
    #### calibrate pixel to actual length mapping
    if (cond == "real"):
        # pntAs = [[0, 0], [320, 927], [703, 827], [828, 805], [904, 768], [938, 762]] # [px]
        # pntBs = [[np.inf, np.inf], [1732, 940], [1365, 828], [1212, 808], [1157, 772], [1123, 763]] # [px]
        pntAs = [[0, 0], [320, 927], [703, 827], [828, 805], [938, 762]] # [px]
        pntBs = [[np.inf, np.inf], [1732, 940], [1365, 828], [1212, 808], [1123, 763]] # [px]
    
    elif (cond == "synth"):
        # ROI_x = [[10, 2038], [433, 1610], [725, 1320], [863, 1203], [916, 1142], [948, 1110]] # [px]
        # ROI_y = [[10, 1526], [10, 1526], [368, 1165], [525, 1010], [608, 927], [652, 884]] # [px]
        # pntAs = [[0, 0], [427, 0], [719, 0], [837, 0], [900, 0], [934, 0]] # [px]
        # pntBs = [[np.inf, np.inf], [1616, 0], [1326, 0], [1209, 0], [1148, 0], [1116, 0]] # [px]
        ROI_x = [[10, 2038], [433, 1610], [725, 1320], [863, 1203], [948, 1110]] # [px]
        ROI_y = [[10, 1526], [10, 1526], [368, 1165], [525, 1010], [652, 884]] # [px]
        pntAs = [[0, 0], [427, 0], [719, 0], [837, 0], [934, 0]] # [px]
        pntBs = [[np.inf, np.inf], [1616, 0], [1326, 0], [1209, 0], [1116, 0]] # [px]
        
        
    px_to_lengths = np.linalg.norm(np.array(pntBs) - np.array(pntAs), ord=2, axis=1)
    px_to_lengths = card_w / px_to_lengths # [mm/px]
    
    ## get the value for d = 150 mm by linear extrapolation: y = a * x + b
    #plt.plot(depths[1:], px_to_lengths[1:]) # check
    a, b, r_value, _, _ = scipy.stats.linregress(depths[1:], px_to_lengths[1:])
    # print(f'linear regress. R^2: {r_value**2:.4f}')
    px_to_lengths[0] = a * depths[0] + b
    del a, b, r_value
    
    #### calibrate defocus blur
    for focus_dist_idx in range(len(focus_dists)):
    # for focus_dist_idx in [0]: # test
        
        focus_dist = focus_dists[focus_dist_idx]
        # print(f"{cond} defocus diameters of U = {focus_dist} mm: [mm]")
        if (viz):
            plt.figure(dpi=fig_dpi)
        
        for depth_idx in range(len(depths)):
        # for depth_idx in [3]: # test
            
            depth = depths[depth_idx]
            
            # read and convert image to GRAY image
            if (cond == "real"):
                img_name = "U_" + str(focus_dist).zfill(4) + "_d_" + str(depth).zfill(4) + "_crop.png"
            
            elif (cond == "synth"):
                img_name = "U_" + str(focus_dist).zfill(4) + "_d_" + str(depth).zfill(4) + ".png"
            
            img = cv2.imread(img_dir + img_name, cv2.IMREAD_UNCHANGED)
            img = (img / 65535.0).astype(np.float32)
            
            if (cond == "real"):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            elif (cond == "synth"):
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
                img = img[ROI_y[depth_idx][0] : ROI_y[depth_idx][1], ROI_x[depth_idx][0] : ROI_x[depth_idx][1]]
                img = cv2.flip(cv2.flip(img, 0), 1)
                
            img_h, img_w = img.shape
            
            
            for row_idx in range(img_h):
            # for row_idx in [1530]: # test
                ## normalize x-axis and y-axis to 0 to 1
                x_coord = np.arange(img_w, dtype=float) * px_to_lengths[depth_idx]
                y_coord = img[row_idx, :]
                y_coord = (y_coord - np.min(y_coord)) / (np.max(y_coord) - np.min(y_coord))
                
                ## align plots to the point around y = 0.5 to x = 0.5
                middle_idx = img_w - np.argmax(np.flip(y_coord) >= 0.5) - 1
                shift = img_w // 2 - middle_idx
                y_coord = ShiftArray(y_coord, shift)
                img[row_idx, :] = y_coord
                
                # plt.plot(x_coord, y_coord) # check
            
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
            
            # print(f'{(x_10 - x_90):.4f}')
            
            if (cond == "real"):
                # real_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90) / px_to_lengths[depth_idx]
                real_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90)
            
            elif (cond == "synth"):
                # synth_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90) / px_to_lengths[depth_idx]
                synth_defocus_D[depth_idx, focus_dist_idx] = (x_10 - x_90)
            
            if (viz):
                # plt.scatter(x_coord, y_coord,s=10)        
                plt.plot(x_coord, y_coord, label=f"d={actual_dists[depth_idx]} mm")
            
            # Y, X = FastDFT(y_coord, x_coord)
            # Y = (Y - np.min(Y)) / (np.max(Y) - np.min(Y))
            # plt.plot(X, Y, label=f"d={depth} mm")
            
        
        #### viz
        if (viz):
            plt.xlim(end_pnts_list[focus_dist_idx])
            # plt.xlim([-6, 6])
            plt.title(f'{cond}, U = {actual_dists[focus_dist_idx]} mm', fontsize=fig_font_size)
            
            plt.xlabel('aligned pixel position [mm]', fontsize=fig_font_size)
            plt.ylabel('relative intensity', fontsize=fig_font_size)
            plt.yticks(fontsize=fig_font_size)
            plt.xticks(fontsize=fig_font_size)
            
            # plt.xlabel('spacial frequency [cycle/mm]')
            # plt.ylabel('magnitude')
            
            plt.legend(fontsize=fig_font_size-2)
            plt.show()
"""
#### linear regression ####
## Consider all focus distances
# slope, intercept, r_squared, _, _ = scipy.stats.linregress(
#     synth_defocus_D.reshape(-1), real_defocus_D.reshape(-1)
# )
# r_squared *= r_squared
# print(f"a={slope:.4f}, b={intercept:.4f}, r_squared={r_squared:.8f}")

## Only consider U = 150, 300 mm
# synth_defocus_D_ = np.delete(np.delete(synth_defocus_D, (4), axis=0), (4), axis=1)
# real_defocus_D_ = np.delete(np.delete(real_defocus_D, (4), axis=0), (4), axis=1)
synth_defocus_D_ = synth_defocus_D_[~np.eye(synth_defocus_D_.shape[0], dtype=bool)].reshape(synth_defocus_D_.shape[0], -1)
real_defocus_D_ = real_defocus_D_[~np.eye(real_defocus_D_.shape[0], dtype=bool)].reshape(real_defocus_D_.shape[0], -1)

slope, intercept, r_squared, _, _ = scipy.stats.linregress(
    # synth_defocus_D[:, :1].reshape(-1), real_defocus_D[:, :1].reshape(-1)
    synth_defocus_D_.reshape(-1),
    real_defocus_D_.reshape(-1),
)
r_squared *= r_squared
print(f"a={slope:.4f}, b={intercept:.4f}, r_squared={r_squared:.8f}")
RMSE = np.sqrt(np.mean((synth_defocus_D_ - real_defocus_D_)**2))
print(f"RMSE: {RMSE}")
"""

