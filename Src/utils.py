#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utility helper functions

@author: Bo-Hsun Chen
"""

import numpy as np
import cv2
import glob
import os

def CropFourCornersLayout(
	image, crop1, crop2, crop3, crop4, pad, segment, fill_value=0,
):
	"""
	Crop 4 regions from an image and place them into a new image like:

		Crop1   [pad_x]   Crop2
		[pad_y]
		Crop3   [pad_x]   Crop4

	with the 4 outer corners aligned to the 4 corners of the output image.

	Parameters
	----------
	image : np.ndarray
		Input image of shape (H, W) or (H, W, C).
	crop1, crop2, crop3, crop4 : tuple
		Crop coordinates in the form (left, right, top, bottom).
		Slicing follows numpy convention: image[top:bottom, left:right]
	pad_x : int
		Horizontal padding between left and right crop groups.
	pad_y : int
		Vertical padding between top and bottom crop groups.
	fill_value : int/float/list/tuple, optional
		Background fill value of the output image. Default is 0 (black).

	Returns
	-------
	out : np.ndarray
		Newly composed cropped image.
	"""

	def do_crop(img, box):
		left, right, top, bottom = box
		return img[top:bottom, left:right]

	# Extract crops
	c1 = do_crop(image, crop1)
	c2 = do_crop(image, crop2)
	c3 = do_crop(image, crop3)
	c4 = do_crop(image, crop4)

	# Sizes
	h1, w1 = c1.shape[:2]
	h2, w2 = c2.shape[:2]
	h3, w3 = c3.shape[:2]
	h4, w4 = c4.shape[:2]

	# Final canvas size
	out_w = max(w1 + 2 * pad + segment + w2, w3 + 2 * pad + segment + w4)
	out_h = max(h1 + 2 * pad + segment + h3, h2 + 2 * pad + segment + h4)

	# Create output canvas
	if image.ndim == 2:
		out = np.full((out_h, out_w), fill_value, dtype=image.dtype)
	else:
		channels = image.shape[2]
		if np.isscalar(fill_value):
			fill_arr = fill_value
		else:
			fill_arr = np.array(fill_value, dtype=image.dtype)
			if fill_arr.shape[0] != channels:
				raise ValueError("fill_value must match number of channels.")
		
		out = np.full((out_h, out_w, channels), fill_arr, dtype=image.dtype)

	# Paste locations
	# Crop 1: top-left
	y1, x1 = pad, pad

	# Crop 2: top-right
	y2, x2 = pad, out_w - w2 - pad

	# Crop 3: bottom-left
	y3, x3 = out_h - h3 - pad, pad

	# Crop 4: bottom-right
	y4, x4 = out_h - h4 - pad, out_w - w4 - pad

	# Paste
	out[y1:y1+h1, x1:x1+w1] = c1
	out[y2:y2+h2, x2:x2+w2] = c2
	out[y3:y3+h3, x3:x3+w3] = c3
	out[y4:y4+h4, x4:x4+w4] = c4

	return out


if __name__ == "__main__":

	src_photo_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/EXPSR_PNG/"
	dst_photo_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/EXPSR_PNG/Cropped/"

	photo_paths = glob.glob(os.path.join(src_photo_dir, "*.png"))
	photo_paths.sort()

	# [left, right, top, bottom]
	crop1 = [374, 811, 184, 546] # [px]
	crop2 = [1256, 1707, 185, 536] # [px]
	crop3 = [378, 819, 1070, 1427] # [px]
	crop4 = [1251, 1704, 1077, 1426] # [px]
	pad = 10 # [px]
	segment = 10 # [px]
	for photo_path in photo_paths:
	# for photo_path in [photo_paths[5]]: # debug

		photo_name = photo_path.split(os.sep)[-1]

		photo = cv2.imread(photo_path, cv2.IMREAD_UNCHANGED)
		assert photo is not None, f"Failed to read {photo_path}"
		
		crop_photo = CropFourCornersLayout(photo, crop1, crop2, crop3, crop4, pad, segment, fill_value=np.iinfo(photo.dtype).max)
		
		assert(cv2.imwrite(
			os.path.join(dst_photo_dir, "crop_" + photo_name),
			crop_photo,
		)), f"Failed to write {os.path.join(dst_photo_dir, 'crop_' + photo_name)}"
	