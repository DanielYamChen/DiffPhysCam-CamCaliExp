#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Intrinsic matrix and radial and tangential distortion calibration for a real camera

ref: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html

@author: Bo-Hsun Chen
"""

import numpy as np
import cv2
import glob
import os
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import argparse


#########################
#### Parse arguments ####
#########################
parser = argparse.ArgumentParser(description='distort_calibrate')
parser.add_argument('--viz_result', action='store_true', help='visualize result')

args = parser.parse_args()
viz_result = args.viz_result

###########################
#### Static parameters ####
###########################
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001) # termination criteria

#### Paths ####
png_dir = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/DISTORT_PNG/"

# cond = "circular_grid"
cond = "chess"

if (cond == "circular_grid"):
    num_cols = 8
    num_rows = num_cols + 1
    grid_size = 10 # [mm]

elif (cond == "chess"):
    num_cols = 10
    num_rows = 7
    grid_size = 20 # [mm]

######################
######## MAIN ########
# #################### 
    
# prepare object points, like (0, 0, 0), (10, 0, 0), (20, 0, 0) ....,(10 * num_rows, 10 * num_cols, 0), unit [mm]
obj_pnts = np.zeros((num_rows * num_cols, 3), np.float32)
obj_pnts[:, : 2] = np.mgrid[0 : grid_size * num_rows : grid_size, 0 : grid_size * num_cols : grid_size].T.reshape(-1, 2)
 
# Arrays to store object points and image points from all the images.
obj_pnts_set = [] # 3d point in real world space
img_pnts_set = [] # 2d points in image plane.

if (cond == "circular_grid"):
    png_paths = glob.glob(os.path.join(png_dir, "*_grid.png"))

elif (cond == "chess"):
    png_paths = glob.glob(os.path.join(png_dir, "*_chess.png"))

png_paths.sort() 

#### Setup SimpleBlobDetector parameters ####
params = cv2.SimpleBlobDetector_Params()

# Change thresholds
params.minThreshold = 20 # 10
params.maxThreshold = 240 # 250

# Filter by Area.
params.filterByArea = True
params.minArea = 50
params.maxArea = 5000

# Filter by Circularity
params.filterByCircularity = True
params.minCircularity = 0.5

# Filter by Convexity
params.filterByConvexity = True
params.minConvexity = 0.7

# Filter by Inertia
params.filterByInertia = True
params.minInertiaRatio = 0.1

# Create a detector with the parameters
detector = cv2.SimpleBlobDetector_create(params)
chess_thres = 0.4 * 255

for png_path_idx in range(len(png_paths)):
# for png_path_idx in [0]: # test
    
    png_path = png_paths[png_path_idx]
    
    img = cv2.imread(png_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # gray[gray > chess_thres] = 255
    # gray[gray <= chess_thres] = 0
    
    # plt.figure()
    # plt.imshow(gray, cmap='gray')
    # plt.show()
    
    
    # Find the chess board corners
    if (cond == "circular_grid"):
        ret, corners = cv2.findCirclesGrid(
            gray,
            (num_rows, num_cols),
            # flags=(cv2.CALIB_CB_SYMMETRIC_GRID + cv2.CALIB_CB_CLUSTERING),
            blobDetector=detector,
        )
    elif (cond == "chess"):
        ret, corners = cv2.findChessboardCorners(
            gray,
            (num_rows, num_cols),
            None,
        )
    
    # If found, add object points, image points (after refining them)
    if (ret == True):
        print(f"Img [{png_path_idx+1}/{len(png_paths)}] finds pattern")
        obj_pnts_set.append(obj_pnts)
    
        ## refine the corner locations
        corners2 = cv2.cornerSubPix(
            gray, corners,
            (num_cols + 3, num_cols + 3),
            (-1, -1),
            criteria
        )
        img_pnts_set.append(corners2)
        
        # Draw and display the corners
        if (viz_result):
            plt.figure(dpi=200)
            cv2.drawChessboardCorners(img, (num_rows, num_cols), corners2, ret)
            plt.imshow(img)
            plt.show(block=False)
        
    else:
        print(f"Img [{png_path_idx+1}/{len(png_paths)}] does not find pattern")
    
        
print(f"{len(obj_pnts_set)} patterns found")

RMSE, intrinsic_mtx, distort, rvecs, tvecs = cv2.calibrateCamera(obj_pnts_set, img_pnts_set, gray.shape[::-1], None, None)
print(f"RMSE={RMSE:.6f}")

#### validation ####
img = cv2.imread(png_paths[0])
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
newcameramtx, roi = cv2.getOptimalNewCameraMatrix(intrinsic_mtx, distort, (w,h), 1, (w,h))

distort = distort.reshape(-1)
print(f"(k1, k2, k3) = {distort[0]:.6f}, {distort[1]:.6f}, {distort[4]:.6f}")

## undistort
undistort_img = cv2.undistort(img, intrinsic_mtx, distort, None, newcameramtx)

# mask the image
mask = np.zeros_like(img, dtype=bool)
x, y, w, h = roi
mask[y : y+h, x : x+w] = True
undistort_img *= mask

if (viz_result):
    plt.figure(dpi=200)
    plt.imshow(undistort_img)
    plt.show(block=True)




