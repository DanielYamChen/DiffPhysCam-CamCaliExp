#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate motion blur using experiments of a rotating disk

@author: Bo-Hsun Chen
"""

import cv2
import numpy as np
import glob
import os.path as osp
import os
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from math import pi
from scipy.signal import medfilt
import argparse

#########################
#### Parse arguments ####
#########################
parser = argparse.ArgumentParser(description='vignet_calibrate')
parser.add_argument('--viz_result', action='store_true', help='visualize result')

args = parser.parse_args()
viz_result = args.viz_result

##########################
###### Parameters ########
##########################

#### Paths ####
photo_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/MOTION_PNG/"
img_base_dir_prefix = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Synth/MOTION_PNG/Iter"
# phase_base_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/MotionBlurCali/viz_cam/"
# dst_img_dir = "../Data/Synth/MOTION_PNG/"
# dst_img_dir = "../Data/Synth/MOTION_PNG_DIFF/"
	
#### Static parameters ####
voltages = [1000, 1500, 2000]
rot_speed_levels = ["Low", "Medium", "High"]

## Image Coordinates: +X: Right, +Y: Down
real_disk_center = [1028, 769] # [px], (x, y)
real_disk_radius_px = 796 # [px], disk radius
real_angle_exclude_range = [-150, -30] # [deg]

synth_disk_center = [1024, 768] # [px], (x, y)
synth_disk_radius_px = 810 # [px], disk radius
synth_angle_exclude_range = [0, 0] # [deg]
# img_idx_range = [20, 220]

portion = 0.5
pad = 3500 # for portion = 0.5
# portion = 0.8
# pad = 1650 # for portion = 0.8


disk_radius_ROI = [2.0/3 * portion, 2.0/3] # [1/1]
angle_div_precision = 100 # 0.01 deg

#### Vizualization ####
fig_dpi = 400
fig_font_size = 16

#####################################
######## Function Set Starts ########
#####################################


def mean_filter_manual(signal, window_size):
    """
    Applies a 1D mean filter to a signal using a manual loop.
    
    Args:
        signal (np.array): The input 1D signal.
        window_size (int): The size of the moving average window. Must be an odd number.
    
    Returns:
        np.array: The filtered signal.
    """
    if window_size % 2 == 0:
        raise ValueError("Window size must be an odd number.")
    
    half_window = window_size // 2
    filtered_signal = np.copy(signal).astype(float) # Create a copy to avoid modifying original
    
    for i in range(len(signal)):
        # Define the window boundaries
        start_index = max(0, i - half_window)
        end_index = min(len(signal), i + half_window + 1)
        
        # Calculate the mean of the values within the window
        filtered_signal[i] = np.mean(signal[start_index:end_index])
        
    return filtered_signal


def FirstFallCrossingIdx(y, level=0.5):
    """
    Return the fractional index (float) where y first crosses `level` on a falling edge.
    Uses linear interpolation between samples i (>= level) and i+1 (< level).
    Returns None if no such crossing exists.
    """
    y = np.asarray(y, dtype=float)
    hi = y[:-1] >= level
    lo = y[1:]   <  level
    edges = np.where(hi & lo)[0]
    if edges.size == 0:
        return None
    i = edges[0]
    y0, y1 = y[i], y[i+1]
    # linear interpolation: y(i + t) = y0 + t*(y1 - y0) == level
    t = (y0 - level) / (y0 - y1) if (y0 != y1) else 0.0
    return i + np.clip(t, 0.0, 1.0)


def ShiftToIndex(y, frac_shift, fill_value=np.nan):
    """
    Shift a 1D array by a (possibly fractional) number of samples, positive = right.
    Implemented via interpolation; avoids circular wrap of np.roll.
    """
    n = len(y)
    x_src = np.arange(n, dtype=float) - frac_shift
    # values outside original range become NaN
    valid = (x_src >= 0) & (x_src <= n - 1)
    out = np.full(n, fill_value, dtype=float)
    # linear interpolation by hand (faster than np.interp for many arrays)
    x0 = np.floor(x_src[valid]).astype(int)
    x1 = np.clip(x0 + 1, 0, n - 1)
    w  = x_src[valid] - x0
    out[valid] = (1 - w) * y[x0] + w * y[x1]
    return out


def AlignSignals(signals, target_x=12500, level=0.5, dx=1.0):
    """
    signals: list/array of 1D arrays of equal length
    target_x: desired x-location in the same units as sampling (index units if dx=1)
    level: threshold for falling-edge crossing
    dx: sampling step; if your x axis is index -> x = i*dx, set dx accordingly

    Returns: aligned_signals (np.ndarray), shifts_in_samples (np.ndarray)
    """
    signals = [np.asarray(s, dtype=float) for s in signals]
    n = len(signals[0])
    assert all(len(s) == n for s in signals), "All signals must have the same length"

    target_idx = target_x / dx  # fractional index to place the crossing at
    shifts = []
    aligned = []

    for s in signals:
        x_cross = FirstFallCrossingIdx(s, level=level)
        if x_cross is None:
            # no falling edge; keep unshifted
            shifts.append(0.0)
            aligned.append(s.astype(float))
            continue
        # positive shift means move right: new_index = old_index + shift
        shift_samples = target_idx - x_cross
        shifts.append(shift_samples)
        aligned.append(ShiftToIndex(s, shift_samples))

    return np.vstack(aligned), np.array(shifts)


def AlignFirstFall(y, cond, target_x=12500, level=0.5, high=0.9, dx=1.0, fill_value=np.nan):
    """
    Shift 1D signal so the FIRST falling-edge crossing at `level` lands at x=target_x.
    Uses linear interpolation for sub-sample accuracy and pads with `fill_value`.
    
    y : 1D array
    target_x : desired x-location (same units as your x-axis)
    level : threshold to detect the falling edge
    dx : sample spacing of y (if x_i = i*dx). Keep dx=1 if x is sample index.
    fill_value : value to pad where shifting moves data out of range

    Returns: y_aligned (1D float array), shift_samples (float)
    """
	
    y = np.asarray(y, dtype=float)
	
	# 0) Make the signal starting from a high level
    if (cond == "synth"):
	    # filtered_y = medfilt(y, kernel_size=5)
	    filtered_y = mean_filter_manual(y, 5)
	    head_shift = np.argmax(filtered_y > high)
	
    elif (cond == "real"):
        head_shift = np.argmax(y > high)
	
    y = y[head_shift : ]
	
    # 1) find first falling-edge crossing y >= level then next < level
    hi = y[:-1] >= level
    lo = y[1:]   <  level
    edges = np.flatnonzero(hi & lo)
    # print(edges + head_shift)
    if edges.size == 0:
        # no falling crossing found; return unchanged
        return y.copy(), 0.0

    i = edges[0]
    y0, y1 = y[i], y[i+1]
    # fractional crossing index between i and i+1
    t = 0.0 if y0 == y1 else (y0 - level) / (y0 - y1)
    x_cross = i + np.clip(t, 0.0, 1.0)

    # 2) compute shift to place crossing at target_x
    target_idx = target_x / dx
    shift = target_idx - x_cross # +shift moves right

    # 3) shift via linear interpolation (no wraparound)
    n = len(y)
    x_src = np.arange(n, dtype=float) - shift
    out = np.full(n, fill_value, float)
    valid = (x_src >= 0) & (x_src <= n - 1)

    x0 = np.floor(x_src[valid]).astype(int)
    x1 = np.minimum(x0 + 1, n - 1)
    w  = x_src[valid] - x0
    out[valid] = (1 - w) * y[x0] + w * y[x1]

    return out, shift - head_shift


def BuildPixToAngleMatrix(pic_path, disk_radius_px, disk_center):
	"""
	Build a look-up table to place pixel's intensity to an angle-indexed array

	Args:
		pic_path: path to the input image of the disk
		disk_radius_px: radius of the disk in pixels
		disk_center: (x, y) pixel coordinates of the disk center
	
	Returns:
		px_to_angle_matrix: 2D array of same shape as the cropped image, with values in [0, N-1] indicating angle index, or -1 for excluded pixels
		mask: boolean 2D array where True indicates valid pixels (not excluded)
		px_angle_counts: 1D array of length N counting how many pixels correspond to each angle index
		crop_coords: [crop_U, crop_D, crop_L, crop_R] pixel coordinates of the cropped image region
	"""
	
	pic = cv2.imread(pic_path, cv2.IMREAD_UNCHANGED)
	pic_h, pic_w = pic.shape[:2]
	# crop pic and convert to grayscale
	disk_radius_max = round(disk_radius_px * disk_radius_ROI[1])
	pic_crop_U = max(0, disk_center[1] - disk_radius_max)
	pic_crop_D = min(pic_h, disk_center[1] + disk_radius_max)
	pic_crop_L = max(0, disk_center[0] - disk_radius_max)
	pic_crop_R = min(pic_w, disk_center[0] + disk_radius_max)
	pic = pic[pic_crop_U : pic_crop_D, pic_crop_L : pic_crop_R,	0]

	px_to_angle_matrix = np.zeros(pic.shape, dtype=int)
	px_angle_counts = np.zeros(360 * angle_div_precision, dtype=int)
	for x in range(pic.shape[1]):
		for y in range(pic.shape[0]):
			nrmlz_x = x / disk_radius_px - disk_radius_ROI[1]
			nrmlz_y = y / disk_radius_px - disk_radius_ROI[1]
			nrmlz_r = np.linalg.norm([nrmlz_x, nrmlz_y])
			angle = np.arctan2(nrmlz_y, nrmlz_x) * 180.0/pi # [deg]
			if ((angle_exclude_range[0] < angle and angle < angle_exclude_range[1]) or (nrmlz_r < disk_radius_ROI[0]) or (nrmlz_r > disk_radius_ROI[1])):
				px_to_angle_matrix[y, x] = -1
	# 			px_angle_counts[px_to_angle_matrix[y, x] - 1] = -1
			
			else:
				px_to_angle_matrix[y, x] = round((angle + 180.0) * angle_div_precision)
				px_angle_counts[px_to_angle_matrix[y, x] - 1] += 1

	# viz
# 	plt.figure(dpi=fig_dpi)
# 	plt.imshow(px_to_angle_matrix > 0)
# 	plt.show()

	# mask valid labels and map 1..N -> 0..N-1
	mask = px_to_angle_matrix > 0
	px_to_angle_matrix = (px_to_angle_matrix[mask].astype(np.intp) - 1).ravel()
	
	return px_to_angle_matrix, mask, px_angle_counts, [pic_crop_U, pic_crop_D, pic_crop_L, pic_crop_R]


def PulseBandwidth(y, dx=1.0, level_frac=0.10, level=None):
	"""
	Return (bandwidth, x_left, x_right) at the 10%–10% points.

	y : 1D array
	dx : sample spacing (time or freq step)
	level_frac : if `level` is None, threshold = min(y) + level_frac*(max(y)-min(y))
	level : absolute threshold (overrides level_frac)

	Robust to plateaus/noise: chooses the thresholded run that contains the global peak.
	"""
	y = np.asarray(y, dtype=float)
	n = y.size
	if n < 2:
		return 0.0, None, None

	ymin, ymax = np.min(y), np.max(y)
	if level is None:
		th = ymin + level_frac * (ymax - ymin)
	else:
		th = float(level)

	above = y >= th
	if not np.any(above):
		return 0.0, None, None

	# Find rising (+1) and falling (-1) transitions in the boolean mask
	d = np.diff(above.astype(np.int8))
	rising = np.flatnonzero(d == 1) + 1
	falling = np.flatnonzero(d == -1) + 1
	if above[0]:
		rising = np.r_[0, rising]
	if above[-1]:
		falling = np.r_[falling, n]

	# Select the run that contains the global maximum
	imax = int(np.argmax(y))
	seg_idx = None
	for k, (l, r) in enumerate(zip(rising, falling)):
		if l <= imax < r:
			seg_idx = k
			break
	if seg_idx is None:
		# Fallback: pick the longest run
		k = np.argmax(falling - rising)
		l, r = rising[k], falling[k]
	else:
		l, r = rising[seg_idx], falling[seg_idx]

	# Sub-sample interpolation for left crossing between l-1 and l
	if l == 0:
		x_left = 0.0
	else:
		y0, y1 = y[l-1], y[l]
		den = (y1 - y0)
		t = 0.0 if den == 0 else (th - y0) / den
		t = np.clip(t, 0.0, 1.0)
		x_left = (l-1) + t

	# Sub-sample interpolation for right crossing between r-1 and r
	if r >= n:
		x_right = float(n-1)
	else:
		y0, y1 = y[r-1], y[r]
		den = (y1 - y0)
		t = 0.0 if den == 0 else (th - y0) / den
		t = np.clip(t, 0.0, 1.0)
		x_right = (r-1) + t

	bandwidth = (x_right - x_left) * dx
	return bandwidth, x_left * dx, x_right * dx

###################################
######## Function Set Ends ########
###################################

######################
######## MAIN ########
######################

round_start = 0
num_rounds = 3
motion_blur_gain = 1.000

## round_idx, 0: real photos; >=1: synthetic images
for round_idx in range(round_start, round_start + num_rounds):
	
	#### Real Photo Part ####
	if (round_idx == 0):
		
		# voltages = [1500] # debug
		expsr_times = [30, 50, 70, 90, 110, 130]
		# expsr_times = [30, 40, 50, 60, 70, 90, 110, 130]
		# expsr_times = [130] # debug
		
		## Build the dict table entry
		photo_results = {}
		for voltage in voltages:
			photo_results[voltage] = {}
			for expsr_t in expsr_times:
				photo_results[voltage][expsr_t] = []
		
		## Get all photo paths
		photo_paths = glob.glob(osp.join(photo_dir, "V_*.png"))
		photo_paths.sort()
		
		### Build a look-up table to place pixel's intensity to an angle-indexed array ###
		photo = cv2.imread(photo_paths[0], cv2.IMREAD_UNCHANGED)
		photo_h, photo_w = photo.shape[:2]
		
		## Crop photo and convert to grayscale
		disk_radius_max = round(real_disk_radius_px * disk_radius_ROI[1])
		photo_crop_U = max(0, real_disk_center[1] - disk_radius_max)
		photo_crop_D = min(photo_h, real_disk_center[1] + disk_radius_max)
		photo_crop_L = max(0, real_disk_center[0] - disk_radius_max)
		photo_crop_R = min(photo_w, real_disk_center[0] + disk_radius_max)
		photo = photo[photo_crop_U : photo_crop_D, photo_crop_L : photo_crop_R,	0]
		
		px_to_angle_matrix = np.zeros(photo.shape, dtype=int)
		px_angle_counts = np.zeros(360 * angle_div_precision, dtype=int)
		for x in range(photo.shape[1]):
			for y in range(photo.shape[0]):
				nrmlz_x = x / real_disk_radius_px - disk_radius_ROI[1]
				nrmlz_y = y / real_disk_radius_px - disk_radius_ROI[1]
				nrmlz_r = np.linalg.norm([nrmlz_x, nrmlz_y])
				angle = np.arctan2(nrmlz_y, nrmlz_x) * 180.0/pi # [deg]
				if ((real_angle_exclude_range[0] < angle and angle < real_angle_exclude_range[1]) or
		            (nrmlz_r < disk_radius_ROI[0])or
					(nrmlz_r > disk_radius_ROI[1])):
					px_to_angle_matrix[y, x] = -1
					# px_angle_counts[px_to_angle_matrix[y, x] - 1] = -1
				
				else:
					px_to_angle_matrix[y, x] = round((angle + 180.0) * angle_div_precision)
					px_angle_counts[px_to_angle_matrix[y, x] - 1] += 1
		
		# viz
		# plt.figure(dpi=fig_dpi)
		# plt.imshow(px_to_angle_matrix > 0)
		# plt.show()
		
		## Mask valid labels and map 1..N -> 0..N-1
		mask = px_to_angle_matrix > 0
		px_to_angle_matrix = (px_to_angle_matrix[mask].astype(np.intp) - 1).ravel()
		
		for voltage in voltages:
			for expsr_t in expsr_times:
				
				# viz
				# plt.figure(dpi=fig_dpi)
				
				for idx in range(1, 6):
			
					photo_path = photo_dir + f"V_{str(voltage)}_t_{str(expsr_t).zfill(4)}_{str(idx)}.png"
					
					## read photo
					photo = cv2.imread(photo_path, cv2.IMREAD_UNCHANGED)
					photo = photo.astype(np.float32) / np.iinfo(photo.dtype).max
					
					# crop photo and convert to grayscale
					disk_radius_max = round(real_disk_radius_px * disk_radius_ROI[1])
					photo = photo[photo_crop_U : photo_crop_D, photo_crop_L : photo_crop_R,	:]
					photo = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
						
					# viz
					# plt.figure(dpi=fig_dpi)
					# plt.imshow(photo, cmap='gray')
					# plt.show()
					
					## calculate averaged intensity for each angle entry
					photo = photo[mask].astype(float).ravel()
					photo_result = np.bincount(px_to_angle_matrix, weights=photo, minlength=len(px_angle_counts))
					photo_result = photo_result / px_angle_counts
				
					# shift data to become [14999:35999] + [0:2999]
					photo_result = np.append(
						photo_result[(180 + real_angle_exclude_range[1]) * 100 - 1: 35999],
						photo_result[ : (180 + real_angle_exclude_range[0]) * 100]
					)
				
					## Normalize y-axis to 0 to 1
					max_ = np.nanmax(photo_result)
					min_ = np.nanmin(photo_result)
					photo_result = (photo_result - min_) / (max_ - min_)
					
					# viz
					# plt.figure(dpi=fig_dpi)
					# plt.plot(photo_result)
					# plt.show()
					
					shift_photo_result, _ = AlignFirstFall(photo_result, "real", target_x=12500, level=0.5, high=0.9, dx=1.0)
					
					pad_factor = 1.0
					if (12500 - round(pad_factor * pad) < 0):
						shift_photo_result = np.append(np.full(round(pad_factor * pad) - 12500, np.nan), shift_photo_result)
					
					head = 12500 - round(pad_factor * pad)
					
					if (len(shift_photo_result) < 12500 + round(pad_factor * pad)):
						shift_photo_result = np.append(
							shift_photo_result,
							np.full(12500 + round(pad_factor * pad) - len(shift_photo_result), np.nan)
						)
						
					tail = 12500 + round(pad_factor * pad)
					
					photo_results[voltage][expsr_t].append(shift_photo_result[head: tail])
					# photo_results[voltage][expsr_t].append(shift_photo_result[: 14000])
					
					# viz
					# plt.plot(photo_results[voltage][expsr_t][-1])
					
				# viz
				# print(f"{voltage} mV, {expsr_t} ms")
				# plt.show()
		
		### Average aligned and cropped step-down signals ###
		for voltage in voltages:
			for expsr_t in expsr_times:
				signal = np.vstack(photo_results[voltage][expsr_t])
				signal = np.nanmean(signal, axis=0)
				
				# viz
				# print(f"{voltage} mV, {expsr_t} ms")
				# plt.figure(dpi=fig_dpi)
				# plt.plot(signal)
				# plt.show()
				
				# store the result
			
				photo_results[voltage][expsr_t] = signal
				
		
		### Calculate transition angles ###
		real_trans_angles = []
		for voltage in voltages:
			temp = []
			# viz
			if (viz_result):
				plt.figure(dpi=fig_dpi)
			
			for expsr_t in expsr_times:
				signal = photo_results[voltage][expsr_t]
				
				## normalize y-axis to 0 to 1 again
				y_coord = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))
				
				## Find 90% and 10% positions in [mm]
				y_90_idx = np.argmax(y_coord <= 0.9)
				y_10_idx = np.argmax(y_coord <= 0.1)
				temp.append(y_10_idx - y_90_idx)
				
				# bandwidth = len(y_coord) - (np.argmax(y_coord <= 0.1) + np.argmax(y_coord[::-1] <= 0.1))
				# temp.append(bandwidth)
				
				# viz
				if (viz_result):
					# print(f"{voltage} mV, {expsr_t} ms")
					plt.plot(np.arange(0, 2 * pad / 100, 0.01), y_coord, label=f"t={expsr_t} ms")
					plt.xlabel('Angle [deg]', fontsize=fig_font_size)
					plt.ylabel('Pixel Intensity', fontsize=fig_font_size)
					plt.xticks(fontsize=fig_font_size)
					plt.yticks(fontsize=fig_font_size)
			
			# viz
			if (viz_result):
				plt.legend(fontsize=fig_font_size - 2)
				plt.show(block=False)
			
			real_trans_angles.append(np.array(temp))
		
		real_trans_angles = np.vstack(real_trans_angles)
		real_trans_angles = real_trans_angles / angle_div_precision

		## Print out results
		print("")
		print("\nReal, Transitional angles (deg)")
		for voltage_idx in range(len(voltages)):
			print(f"{rot_speed_levels[voltage_idx]}", end='\t')
			for expsr_t_idx in range(len(expsr_times)):
				print(f"{real_trans_angles[voltage_idx, expsr_t_idx]: .2f}", end='\t')
			
			print("")
		
		print()
		
		# for voltage_idx in range(len(voltages)):
		# 	print(f"{voltages[voltage_idx]} mV")
		# 	plt.figure(dpi=fig_dpi)
		# 	plt.plot(expsr_times, np.array(transition_angles[voltage_idx]) / angle_div_precision)
		# 	plt.show()


	#### Synth Image Part ####
	else:
		
		# voltages = [1500] # debug
		expsr_times = [30, 50, 70, 90, 110, 130]
		# expsr_times = [30, 40, 50, 60, 70]
		# expsr_times = [130] # debug
		
		## build the dict table entry
		img_results = {}
		img_path_dict = {}
		for voltage in voltages:
			
			img_results[voltage] = {}
			img_path_dict[voltage] = {}
			
			for expsr_t in expsr_times:
				img_results[voltage][expsr_t] = []
				img_path_dict[voltage][expsr_t] = []
		
		## Get all image paths
		for voltage in voltages:
			for expsr_t in expsr_times:
				img_path_dict[voltage][expsr_t] = glob.glob(osp.join(img_base_dir_prefix + str(round_idx - 1) + "/", f"V_{str(voltage)}_t_{str(expsr_t).zfill(4)}", "*.png"))
				img_path_dict[voltage][expsr_t].sort()
		
		### Build a look-up table to place pixel's intensity to an angle-indexed array ###
		img = cv2.imread(img_path_dict[voltages[0]][expsr_times[0]][0], cv2.IMREAD_UNCHANGED)
		img_h, img_w = img.shape[:2]
		# crop img and convert to grayscale
		disk_radius_max = round(synth_disk_radius_px * disk_radius_ROI[1])
		img_crop_U = max(0, synth_disk_center[1] - disk_radius_max)
		img_crop_D = min(img_h, synth_disk_center[1] + disk_radius_max)
		img_crop_L = max(0, synth_disk_center[0] - disk_radius_max)
		img_crop_R = min(img_w, synth_disk_center[0] + disk_radius_max)
		img = img[img_crop_U : img_crop_D, img_crop_L : img_crop_R,	0]
		
		px_to_angle_matrix = np.zeros(img.shape, dtype=int)
		px_angle_counts = np.zeros(360 * angle_div_precision, dtype=int)
		for x in range(img.shape[1]):
			for y in range(img.shape[0]):
				nrmlz_x = x / synth_disk_radius_px - disk_radius_ROI[1]
				nrmlz_y = y / synth_disk_radius_px - disk_radius_ROI[1]
				nrmlz_r = np.linalg.norm([nrmlz_x, nrmlz_y])
				angle = np.arctan2(nrmlz_y, nrmlz_x) * 180.0/pi # [deg]
				if ((nrmlz_r < disk_radius_ROI[0]) or (nrmlz_r > disk_radius_ROI[1])):
					px_to_angle_matrix[y, x] = -1
					# px_angle_counts[px_to_angle_matrix[y, x] - 1] = -1
				
				else:
					px_to_angle_matrix[y, x] = round((angle + 180.0) * angle_div_precision)
					px_angle_counts[px_to_angle_matrix[y, x] - 1] += 1
		
		# viz
		# plt.figure(dpi=fig_dpi)
		# plt.imshow(px_to_angle_matrix > 0)
		# plt.show()
		
		# mask valid labels and map 1..N -> 0..N-1
		mask = px_to_angle_matrix > 0
		px_to_angle_matrix = (px_to_angle_matrix[mask].astype(np.intp) - 1).ravel()
		
		for voltage in voltages:
			for expsr_t in expsr_times:
				
				print(f"Processing {voltage} mV, {expsr_t} ms...")

				# viz
				# plt.figure(dpi=fig_dpi)
			
				for img_idx in range(10, 110):
			
					img_path = img_path_dict[voltage][expsr_t][img_idx]
					
					## read image
					img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
					img = img.astype(np.float32) / np.iinfo(img.dtype).max
					
					# crop image and convert to grayscale
					disk_radius_max = round(synth_disk_radius_px * disk_radius_ROI[1])
					img = img[img_crop_U : img_crop_D, img_crop_L : img_crop_R,	:]
					img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
						
					# viz
					# plt.figure(dpi=fig_dpi)
					# plt.imshow(img, cmap='gray')
					# plt.show()
					
					## calculate averaged intensity for each angle entry
					img = img[mask].astype(float).ravel()
					img_result = np.bincount(px_to_angle_matrix, weights=img, minlength=len(px_angle_counts))
					img_result = img_result / px_angle_counts
				
					## Normalize y-axis to 0 to 1
					max_ = np.nanmax(img_result)
					min_ = np.nanmin(img_result)
					img_result = (img_result - min_) / (max_ - min_)
					
					## ignore wrong data
					if (np.argmax(img_result <= 0.1) - np.argmax(img_result <= 0.9) < 250):
						continue
					
					else:
						# viz
						# plt.figure(dpi=fig_dpi)
						# plt.plot(img_result)
						# plt.show()
						
						shift_img_result, _ = AlignFirstFall(img_result, "synth", target_x=12500, level=0.5, high=0.9, dx=1.0)
						
						pad_factor = 1.0
						if (12500 - round(pad_factor * pad) < 0):
							shift_img_result = np.append(np.full(round(pad_factor * pad) - 12500, np.nan), shift_img_result)
						
						head = 12500 - round(pad_factor * pad)
						
						if (len(shift_img_result) < 12500 + round(pad_factor * pad)):
							shift_img_result = np.append(
								shift_img_result,
								np.full(12500 + round(pad_factor * pad) - len(shift_img_result), np.nan)
							)
							
						tail = 12500 + round(pad_factor * pad)
						
						if (shift_img_result[head + 6000] > 0.5):
							continue
						
						img_results[voltage][expsr_t].append(shift_img_result[head : tail])
						# img_results[voltage][expsr_t].append(shift_img_result[:14000])
						
						# viz
						# plt.plot(img_results[voltage][expsr_t][-1])
					
				# viz
				# print(f"{voltage} mV, {expsr_t} ms")
				# plt.show()
		
		### Average aligned and cropped step-down signals ###
		for voltage in voltages:
			for expsr_t in expsr_times:
				signal = np.vstack(img_results[voltage][expsr_t])
				signal = np.nanmean(signal, axis=0)
				
				# viz
				# print(f"{voltage} mV, {expsr_t} ms")
				# plt.figure(dpi=fig_dpi)
				# plt.plot(signal)
				# plt.show()
				
				# Store the result
				img_results[voltage][expsr_t] = signal
				
		### Calculate transition angles ###
		synth_trans_angles = []
		for voltage in voltages:
			temp = []
			# viz
			if (viz_result and round_idx == round_start + num_rounds - 1):
				plt.figure(dpi=fig_dpi)
			
			for expsr_t in expsr_times:
				signal = img_results[voltage][expsr_t]
				
				## normalize y-axis to 0 to 1 again
				y_coord = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))
				
				## Find 90% and 10% positions in [mm]
				y_90_idx = np.argmax(y_coord <= 0.9)
				y_10_idx = np.argmax(y_coord <= 0.1)
				temp.append(y_10_idx - y_90_idx)

				# bandwidth = len(y_coord) - (np.argmax(y_coord <= 0.1) + np.argmax(y_coord[::-1] <= 0.1))
				# temp.append(bandwidth)
				
				# viz
				if (viz_result and round_idx == round_start + num_rounds - 1):
					# print(f"{voltage} mV, {expsr_t} ms")
					plt.plot(np.arange(0, 2 * pad / 100, 0.01), y_coord, label=f"t={expsr_t} ms")
					plt.xlabel('angle [deg]', fontsize=fig_font_size)
					plt.ylabel('pixel intensity', fontsize=fig_font_size)
					plt.xticks(fontsize=fig_font_size)
					plt.yticks(fontsize=fig_font_size)

			# viz
			if (viz_result and round_idx == round_start + num_rounds - 1):
				plt.legend(fontsize=fig_font_size - 2)
				plt.show(block=False)
			
			synth_trans_angles.append(np.array(temp))
		
		synth_trans_angles = np.vstack(synth_trans_angles)
		synth_trans_angles = synth_trans_angles / angle_div_precision

		## Print out results
		print("")
		print("\nSynth, Transitional angles (deg)")
		for voltage_idx in range(len(voltages)):
			print(f"{rot_speed_levels[voltage_idx]}", end='\t')
			for expsr_t_idx in range(len(expsr_times)):
				print(f"{synth_trans_angles[voltage_idx, expsr_t_idx]: .2f}", end='\t')
			
			print("")
		
		print()

		## Calculate error rate
		mean_err_rate = np.mean(np.abs(synth_trans_angles - real_trans_angles) / real_trans_angles)
		print(f"Round {round_idx}, motion_blur_gain ={motion_blur_gain: .3f}")
		print(f"mean error rate: {(mean_err_rate * 100.0): .2f} %")
		print()

		## Update motion blur gain for the next round
		motion_blur_gain *= np.mean(real_trans_angles / synth_trans_angles)
		
		# for voltage_idx in range(len(voltages)):
		# 	print(f"{voltages[voltage_idx]} mV")
		# 	plt.figure(dpi=fig_dpi)
		# 	plt.plot(expsr_times, np.array(transition_angles[voltage_idx]) / angle_div_precision)
		# 	plt.show()

plt.show(block=True)

'''
##################################	
######## Synth Image Part ########
##################################
if ("synth" in conds):
	### Get all image paths
	voltages = [1000, 1500, 2000]
# 	voltages = [1500] # debug
	expsr_times = [30, 50, 70, 90, 110, 130]
# 	expsr_times = [130] # debug
	img_paths = ["/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/MotionBlurCali/phys_cam/V_1000_t_0030/frame_0.png"]
	
	img_results = {}
	phase_angles = {} # [deg]
	average_imgs = {} # (img_h, img_w, 3)
	for voltage in voltages:
		img_results[voltage] = {}
		phase_angles[voltage] = {}
		average_imgs[voltage] = {}
		for expsr_t in expsr_times:
			img_results[voltage][expsr_t] = []
			phase_angles[voltage][expsr_t] = {}
			average_imgs[voltage][expsr_t] = []
	
	px_to_angle_matrix, img_mask, px_angle_counts, img_crops = BuildPixToAngleMatrix(
		img_paths[0], synth_disk_radius_px, synth_disk_center
	)
	[img_crop_U, img_crop_D, img_crop_L, img_crop_R] = img_crops
	
	"""
	### Get "phase angles" of all images
	for voltage in voltages:
		print(f"\nGetting phase angle: voltage = {voltage} mV")
		for expsr_t in expsr_times:
			print(f"Getting phase angle: expsr_t = {expsr_t} ms")
			for img_idx in range(img_idx_range[0], img_idx_range[1]):
# 			for img_idx in [39]: # debug
				img = cv2.imread(osp.join(phase_base_dir, f"V_{voltage}_t_{str(expsr_t).zfill(4)}/", f"frame_{img_idx}.png"))
				img = img.astype(np.float32) / np.iinfo(img.dtype).max
				
				# crop image and convert to grayscale
				disk_radius_max = round(synth_disk_radius_px * disk_radius_ROI[1])
				img = img[img_crop_U : img_crop_D, img_crop_L : img_crop_R,	:]
				img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
				
				# viz
# 				print(img.shape)
# 				plt.figure(dpi=fig_dpi)
# 				plt.imshow(img, cmap='gray')
# 				plt.show()
				
				## Calculate averaged intensity for each angle entry
				img = img[img_mask].astype(float).ravel()
				img_result = np.bincount(px_to_angle_matrix, weights=img, minlength=len(px_angle_counts))
				img_result = img_result / px_angle_counts
				
				# viz
# 				plt.figure(dpi=fig_dpi)
# 				plt.plot(img_result)
# 				plt.show()
				
				## Get the angle-to-shift as the phase angle
				_, shift_angle = AlignFirstFall(img_result, "synth", target_x=18000, level=0.5, high=0.9, dx=1.0)
# 				print(shift_angle/100.0, "deg")
				phase_angles[voltage][expsr_t][img_idx] = (shift_angle / angle_div_precision).astype(np.float32)
				
	### Rotate and average all images for each condition
	for voltage in voltages:
		print(f"\nRotate and average all images: voltage = {voltage} mV")
		for expsr_t in expsr_times:
			print(f"Rotate and average all images: expsr_t = {expsr_t} ms")
			rot_imgs = []
			for img_idx in range(img_idx_range[0], img_idx_range[1]):
# 			for img_idx in [39]: # debug
				img = cv2.imread(osp.join(img_base_dir, f"V_{voltage}_t_{str(expsr_t).zfill(4)}/", f"frame_{img_idx}.png"))
				phase = cv2.imread(osp.join(phase_base_dir, f"V_{voltage}_t_{str(expsr_t).zfill(4)}/", f"frame_{img_idx}.png"))
				img = img - phase
				img = img.astype(np.float32) / np.iinfo(img.dtype).max
				
				## Rotate the image
				img_h, img_w = img.shape[:2]
				rot_mtrx = cv2.getRotationMatrix2D(
					synth_disk_center,
					- phase_angles[voltage][expsr_t][img_idx],
					scale=1.0
				)
				rot_img = cv2.warpAffine(img, rot_mtrx, (img_w, img_h))
				
				# viz
# 				print(img_idx)
# 				plt.figure(dpi=fig_dpi)
# 				plt.imshow(rot_img)
# 				plt.show()
				
				rot_imgs.append(rot_img[np.newaxis, ...] )
				
			## Average rotated images
			rot_imgs = np.vstack(rot_imgs)
			average_img = np.mean(rot_imgs, axis=0)
 			
			# viz
# 			plt.figure(dpi=fig_dpi)
# 			plt.imshow(average_img)
# 			plt.show()
						
			average_imgs[voltage][expsr_t] = average_img
			
			# Save image
			average_img = (average_img * 65535.0).astype(np.uint16)
			cv2.imwrite(
				osp.join(dst_img_dir, f"V_{voltage}_t_{str(expsr_t).zfill(4)}.png"),
				 average_img
			)
	"""
			
	### Convert to 1D signal
	for voltage in voltages:
		print(f"\nConvert to 1D signal: voltage = {voltage} mV")
		for expsr_t in expsr_times:
			print(f"Convert to 1D signal: expsr_t = {expsr_t} ms")
			
			## Read image
			img = cv2.imread(
				osp.join(dst_img_dir, f"V_{voltage}_t_{str(expsr_t).zfill(4)}.png"),
				cv2.IMREAD_UNCHANGED
			)
			img = img.astype(np.float32) / np.iinfo(img.dtype).max
			average_imgs[voltage][expsr_t] = img
# 			img = average_imgs[voltage][expsr_t]
			
# 			img = 1 - np.clip((1 - img) * 200, 0., 1.0)
			
			# Crop image and convert to grayscale
			disk_radius_max = round(synth_disk_radius_px * disk_radius_ROI[1])
			img = img[img_crop_U : img_crop_D, img_crop_L : img_crop_R, :]
			img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
			
			# viz
# 			plt.figure(dpi=fig_dpi)
# 			plt.imshow(img, cmap='gray')
# 			plt.show()
			
			## Calculate averaged intensity for each angle entry
			flat_img = img[img_mask].astype(float).ravel()
			img_result = np.bincount(px_to_angle_matrix, weights=flat_img, minlength=len(px_angle_counts))
			img_result = img_result / px_angle_counts
			
			## Normalize y-axis to 0 to 1
			max_ = np.nanmax(img_result)
			min_ = np.nanmin(img_result)
			img_result = (img_result - min_) / (max_ - min_)
			
			# viz
			print(f"{voltage} mV, {expsr_t} ms")
			plt.figure(dpi=fig_dpi)
			plt.plot(range(2500, 10000), img_result[2500:10000])
			plt.show()
			
			img_results[voltage][expsr_t] = img_result[2500:10000]
			
	### Calculate transition angles ###
	y_90_angles = []
	y_10_angles = []
	bandwidth_angles = []
	
	for voltage in voltages:
		temp1 = []
		temp2 = []
		temp3 = []
		for expsr_t in expsr_times:
			signal = img_results[voltage][expsr_t]
			
			## Find 90% and 10% positions in [mm]
			y_90_idx = np.argmax(signal <= 0.9)
			y_10_idx = 2500 + np.argmax(signal >= 0.1)
# 			bandwidth = (10000 - np.argmax(signal[::-1] > 0.1)) - np.argmax(signal > 0.1)
			bandwidth = (9000 - y_10_idx)
# 			bandwidth, _, _ = PulseBandwidth(signal)
			
			temp1.append(y_90_idx)
			temp2.append(y_10_idx)
			temp3.append(bandwidth)
			
		y_90_angles.append(temp1)
		y_10_angles.append(temp2)
		bandwidth_angles.append(temp3)
	
	
	print("")
	for voltage_idx in range(len(voltages)):
		for expsr_t_idx in range(len(expsr_times)):
			print(
				f"{bandwidth_angles[voltage_idx][expsr_t_idx] / angle_div_precision: .2f}",
				end='\t'
			)
		
		print("")
	
	print("")
	for voltage_idx in range(len(voltages)):
		for expsr_t_idx in range(len(expsr_times)):
			print(
				f"{y_90_angles[voltage_idx][expsr_t_idx] / angle_div_precision: .2f}",
				end='\t'
			)
		
		print("")
	
# 	for voltage_idx in range(len(voltages)):
# 		print(f"{voltages[voltage_idx]} mV")
# 		plt.figure(dpi=fig_dpi)
# 		plt.plot(expsr_times, np.array(transition_angles[voltage_idx]) / angle_div_precision)
# 		plt.show()
'''	




