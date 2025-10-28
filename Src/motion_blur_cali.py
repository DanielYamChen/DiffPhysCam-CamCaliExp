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
angle_exclude_range = [210, 330] # [deg]
disk_radius_ROI = [2.0/3 * 0.5, 2.0/3] # [1/1]
angle_div_precision = 100 # 0.01 deg
fig_dpi = 200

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
photo = photo[
	max(0, disk_center[1] - disk_radius_max) : min(photo_h, disk_center[1] + disk_radius_max),
	max(0, disk_center[0] - disk_radius_max) : min(photo_w, disk_center[0] + disk_radius_max),
	0
]

px_to_angle_matrix = np.zeros(photo.shape, dtype=int)
px_angle_counts = np.zeros(360 * angle_div_precision, dtype=int)
for x in range(photo.shape[1]):
	for y in range(photo.shape[0]):
		nrmlz_x = x / disk_radius_px - disk_radius_ROI[1]
		nrmlz_y = y / disk_radius_px - disk_radius_ROI[1]
		nrmlz_r = np.linalg.norm([nrmlz_x, nrmlz_y])
		angle = np.arctan2(nrmlz_y, nrmlz_x) * 180.0/pi # [deg]
		if ((-150.0 < angle and angle < -30.0) or (nrmlz_r < disk_radius_ROI[0]) or (nrmlz_r > disk_radius_ROI[1])):
			px_to_angle_matrix[y, x] = -1
		else:
			px_to_angle_matrix[y, x] = round((angle + 180.0) * angle_div_precision)
			px_angle_counts[px_to_angle_matrix[y, x] - 1] += 1

"""
# for photo_idx in range(len(photo_paths)):
for photo_idx in [89]: # debug
	photo_path = photo_paths[photo_idx]
	photo_name = photo_path.split(os.sep)[-1][:-4]
	
	## build the dict table entry
	_, voltage, _, expsr_t, _ = photo_name.split("_")
	voltage, expsr_t = int(voltage), int(expsr_t)
	if (expsr_t not in photo_results[voltage]):
		photo_results[voltage][expsr_t] = []
		
	## read photo
	photo = cv2.imread(photo_path, cv2.IMREAD_UNCHANGED)
	photo = photo.astype(np.float32) / np.iinfo(photo.dtype).max
	
	photo_h, photo_w = photo.shape[:2]
	
	# crop photo and convert to grayscale
	disk_radius_max = round(disk_radius_px * disk_radius_ROI[1])
	photo = photo[
		max(0, disk_center[1] - disk_radius_max) : min(photo_h, disk_center[1] + disk_radius_max),
		max(0, disk_center[0] - disk_radius_max) : min(photo_w, disk_center[0] + disk_radius_max),
		:
	]
	photo = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
		
	# viz
	plt.figure(dpi=fig_dpi)
	plt.imshow(photo, cmap='gray')
	plt.show()
	
 	# calculate intensity for each angle
	
	photo_result = []	 
	for x in range(photo.shape[1]):
# 	for x in [1088]: # debug
		for y in range(photo.shape[0]):
# 		for y in [544]:
			nrmlz_x = x / disk_radius_px - disk_radius_ROI[1]
			nrmlz_y = y / disk_radius_px - disk_radius_ROI[1]
			nrmlz_r = np.linalg.norm([nrmlz_x, nrmlz_y])
			angle = np.arctan2(nrmlz_y, nrmlz_x) * 180.0/pi
			if ((-150.0 < angle and angle < -30.0) or (nrmlz_r < disk_radius_ROI[0])):
				continue
			else:
				photo_result.append([angle, photo[y, x]])
	
	photo_result = np.vstack(photo_result)
# 	photo_results[voltage][expsr_t].append(photo_result)

	# viz
	plt.figure(dpi=fig_dpi)
	plt.scatter(photo_result[:, 0], photo_result[:, 1])
	plt.show()
"""			
