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
import matplotlib.pyplot as plt
from math import pi

#### Arguments ####



#### Static parameters ####
## Image Coordinates: +X: Right, +Y: Down
	
photo_dir = "../Data/Real/MOTION_PNG/"
disk_center = [1028, 770] # [px], (x, y)
disk_radius_px = 816 # [px], disk radius
disk_radius_m = 150 # [mm], disk radius
px_scale = disk_radius_m / disk_radius_px # [mm/px], pixel scale
angle_exclude_range = [-150, -30] # [deg]
# portion = 0.8
portion = 0.5
disk_radius_ROI = [2.0/3 * portion, 2.0/3] # [1/1]
angle_div_precision = 100 # 0.01 deg
fig_dpi = 200
# pad = 1650 # for portion = 0.8
pad = 1900 # for portion = 0.5

#####################################
######## Function Set Starts ########
#####################################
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


def AlignFirstFall(y, target_x=12500, level=0.5, high=0.9, dx=1.0, fill_value=np.nan):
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
    y = y[np.argmax(y > high) : ]
	
    # 1) find first falling-edge crossing y >= level then next < level
    hi = y[:-1] >= level
    lo = y[1:]   <  level
    edges = np.flatnonzero(hi & lo)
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
    shift = target_idx - x_cross  # +shift moves right

    # 3) shift via linear interpolation (no wraparound)
    n = len(y)
    x_src = np.arange(n, dtype=float) - shift
    out = np.full(n, fill_value, float)
    valid = (x_src >= 0) & (x_src <= n - 1)

    x0 = np.floor(x_src[valid]).astype(int)
    x1 = np.minimum(x0 + 1, n - 1)
    w  = x_src[valid] - x0
    out[valid] = (1 - w) * y[x0] + w * y[x1]

    return out, shift

###################################
######## Function Set Ends ########
###################################

######################
######## MAIN ########
######################

## Get all photo paths
photo_paths = glob.glob(osp.join(photo_dir, "*.png"))
photo_paths.sort()
photo_results = {
	1000:{},
	1500:{},
	2000:{}
}

### Build a look-up table to place pixel's intensity to an angle-indexed array ###
photo = cv2.imread(photo_paths[0], cv2.IMREAD_UNCHANGED)
photo_h, photo_w = photo.shape[:2]
# crop photo and convert to grayscale
disk_radius_max = round(disk_radius_px * disk_radius_ROI[1])
photo_crop_U = max(0, disk_center[1] - disk_radius_max)
photo_crop_D = min(photo_h, disk_center[1] + disk_radius_max)
photo_crop_L = max(0, disk_center[0] - disk_radius_max)
photo_crop_R = min(photo_w, disk_center[0] + disk_radius_max)
photo = photo[photo_crop_U : photo_crop_D, photo_crop_L : photo_crop_R,	0]

px_to_angle_matrix = np.zeros(photo.shape, dtype=int)
px_angle_counts = np.zeros(360 * angle_div_precision, dtype=int)
for x in range(photo.shape[1]):
	for y in range(photo.shape[0]):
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
plt.figure(dpi=fig_dpi)
plt.imshow(px_to_angle_matrix > 0)
plt.show()

# mask valid labels and map 1..N -> 0..N-1
mask = px_to_angle_matrix > 0
px_to_angle_matrix = (px_to_angle_matrix[mask].astype(np.intp) - 1).ravel()





for photo_idx in range(len(photo_paths)):
# for photo_idx in range(60, 90): # debug
	photo_path = photo_paths[photo_idx]
	photo_name = photo_path.split(os.sep)[-1][:-4]
	
	## build the dict table entry
	_, voltage, _, expsr_t, _ = photo_name.split("_")
	voltage, expsr_t = int(voltage), int(expsr_t)
	if (expsr_t not in photo_results[voltage]):
		photo_results[voltage][expsr_t] = []
	
	# viz
# 	if (photo_idx % 5 == 0):
# 		plt.figure(dpi=fig_dpi)
	
	## read photo
	photo = cv2.imread(photo_path, cv2.IMREAD_UNCHANGED)
	photo = photo.astype(np.float32) / np.iinfo(photo.dtype).max
	
	photo_h, photo_w = photo.shape[:2]
	
	# crop photo and convert to grayscale
	disk_radius_max = round(disk_radius_px * disk_radius_ROI[1])
	photo = photo[photo_crop_U : photo_crop_D, photo_crop_L : photo_crop_R,	:]
	photo = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
		
	# viz
# 	plt.figure(dpi=fig_dpi)
# 	plt.imshow(photo, cmap='gray')
# 	plt.show()
	
 	## calculate averaged intensity for each angle entry
	photo = photo[mask].astype(float).ravel()
	photo_result = np.bincount(px_to_angle_matrix, weights=photo, minlength=len(px_angle_counts))
	photo_result = photo_result / px_angle_counts

	# shift data to become [14999:35999] + [0:2999]
	photo_result = np.append(
		photo_result[(180 + angle_exclude_range[1]) * 100 - 1: 35999],
		photo_result[ : (180 + angle_exclude_range[0]) * 100]
	)

	## Normalize y-axis to 0 to 1 again
	max_ = np.nanmax(photo_result)
	min_ = np.nanmin(photo_result)
	photo_result = (photo_result - min_) / (max_ - min_)
	
	# viz
# 	plt.figure(dpi=fig_dpi)
# 	plt.plot(photo_result)
# 	plt.show()
	
	shift_photo_result, _ = AlignFirstFall(photo_result, target_x=12500, level=0.5, high=0.9, dx=1.0)
	photo_results[voltage][expsr_t].append(shift_photo_result[12500 - pad:12500 + pad])
	
	# viz
# 	plt.figure(dpi=fig_dpi)
# 	plt.plot(shift_photo_result[10600:14400])
# 	if (photo_idx % 5 == 4):
# 		plt.show()

### Average aligned and cropped step-down signals ###
for voltage in photo_results:
	for expsr_t in photo_results[voltage]:
		signal = np.vstack(photo_results[voltage][expsr_t])
		signal = np.nanmean(signal, axis=0)
		
		# viz
# 		print(f"{voltage} mV, {expsr_t} ms")
# 		plt.figure(dpi=fig_dpi)
# 		plt.plot(signal)
# 		plt.show()
		
		# store the result
	
		photo_results[voltage][expsr_t] = signal
		
### Calculate transition angles ###
transition_angles = []
voltages = []
expsr_times = [30, 50, 70, 90, 110, 130]
for voltage in photo_results:
	voltages.append(voltage)
	temp = []
	for expsr_t in photo_results[voltage]:
		signal = photo_results[voltage][expsr_t]
		
		## normalize y-axis to 0 to 1 again
		y_coord = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))
		
		# viz
# 		print(f"{voltage} mV, {expsr_t} ms")
# 		plt.figure(dpi=fig_dpi)
# 		plt.plot(y_coord)
# 		plt.show()
		
		## Find 90% and 10% positions in [mm]
		y_90_idx = np.argmax(y_coord <= 0.9)
		y_10_idx = np.argmax(y_coord <= 0.1)
		
		temp.append(y_10_idx - y_90_idx)
	
	transition_angles.append(temp)

print("")
for voltage_idx in range(len(voltages)):
	for expsr_t_idx in range(len(expsr_times)):
		print(f"{transition_angles[voltage_idx][expsr_t_idx] / angle_div_precision: .2f}", end='\t')
	
	print("")

for voltage_idx in range(len(voltages)):
	print(f"{voltages[voltage_idx]} mV")
	plt.figure(dpi=fig_dpi)
	plt.plot(expsr_times, np.array(transition_angles[voltage_idx]) / angle_div_precision)
	plt.show()