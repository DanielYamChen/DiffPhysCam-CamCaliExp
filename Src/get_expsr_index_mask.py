#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Get the index mask of photos based on color clustering

@author: Bo-Hsun Chen
"""

import rawpy
import os
import glob
import cv2
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np
from scipy.spatial import procrustes, distance_matrix
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import RANSACRegressor
from sklearn.metrics import pairwise_distances
from itertools import permutations

cond = "synth_and_real"
cond = "noise"

mask_name = "index_mask"
sample_name = "sample.png"


# raw_dir = "../Data/RAW/"
# num_cluster = 6 * 4 + 3 + 2
# shrink_factor = 4

## Function to calculate the centroid of a contour
def GetContourCenter(contour):
    M = cv2.moments(contour)
    if M['m00'] == 0:
        return 0, 0
    
    return int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])


def register_2d_points(points1, points2):
    """
    Register two sets of 2D points and find the best-fit transformation.
    
    Parameters:
    points1 (np.ndarray): A Nx2 array of 2D points.
    points2 (np.ndarray): A Nx2 array of 2D points (transformed version of points1).
    
    Returns:
    indices (np.ndarray): The indices of points2 corresponding to points1.
    transformation_matrix (np.ndarray): The transformation matrix (3x3) that best aligns points2 to points1.
    """
    
    # Normalize both sets of points to their centroids
    points1_centered = points1 - np.mean(points1, axis=0)
    points2_centered = points2 - np.mean(points2, axis=0)
    
    # Use Procrustes analysis to find the best-fit transformation
    mtx1, mtx2, disparity = procrustes(points1_centered, points2_centered)
    
    # Use Hungarian algorithm to find the best point correspondences
    cost_matrix = np.linalg.norm(points1_centered[:, None] - points2_centered, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Find the best transformation matrix
    A = np.vstack([points2_centered[col_ind].T, np.ones((1, points2_centered.shape[0]))])
    B = np.vstack([points1_centered.T, np.ones((1, points1_centered.shape[0]))])
    T = np.linalg.lstsq(A.T, B.T, rcond=None)[0].T
    
    # Transformation matrix
    transformation_matrix = np.eye(3)
    transformation_matrix[:2, :2] = T[:2, :2]
    transformation_matrix[:2, 2] = T[:2, 2]
    
    return col_ind, transformation_matrix


def ransac_transform(points1, points2, n_iter=6000, threshold=1):
    """
    Use RANSAC to find the best transformation between two sets of 2D points.
    
    Parameters:
    points1 (np.ndarray): A Nx2 array of 2D points.
    points2 (np.ndarray): A Nx2 array of 2D points (transformed version of points1).
    n_iter (int): Number of RANSAC iterations.
    threshold (float): Distance threshold for inliers.
    
    Returns:
    best_indices (np.ndarray): The indices of points2 corresponding to points1.
    best_transformation_matrix (np.ndarray): The transformation matrix (3x3) that best aligns points2 to points1.
    """
    best_inliers = 0
    best_transformation_matrix = None
    best_indices = None
    
    for _ in range(n_iter):
        # Randomly select a subset of points
        sample_indices = np.random.choice(len(points1), 2, replace=False)
        sample_points1 = points1[sample_indices]
        sample_points2 = points2[sample_indices]
        
        # Compute the transformation matrix for the sample
        A = np.vstack([sample_points2.T, np.ones((1, 2))])
        B = np.vstack([sample_points1.T, np.ones((1, 2))])
        T = np.linalg.lstsq(A.T, B.T, rcond=None)[0].T
        
        # Apply the transformation to all points2
        points2_transformed = np.dot(points2, T[:2, :2].T) + T[:2, 2]
        
        # Compute the distance between transformed points2 and points1
        distances = np.linalg.norm(points1 - points2_transformed, axis=1)
        
        # Find inliers
        inliers = distances < threshold
        n_inliers = np.sum(inliers)
        
        if n_inliers > best_inliers:
            best_inliers = n_inliers
            best_transformation_matrix = T
            best_indices = np.arange(len(points1))[inliers]
    
    # Use the best transformation to find the correspondence
    if best_transformation_matrix is not None:
        points2_transformed = np.dot(points2, best_transformation_matrix[:2, :2].T) + best_transformation_matrix[:2, 2]
        cost_matrix = pairwise_distances(points1, points2_transformed)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        best_indices = col_ind
    
    return best_indices, best_transformation_matrix, best_inliers


# return (norm-2) residual table given affine matrix, source points, and target points
# dim: len(pts_s) * len(pts_t)
def GetResiduals(affine, pts_s, pts_t):
    aug_src = np.concatenate((pts_s.T, np.ones((1, len(pts_s)))), axis=0) # dim: 3 * len(pts_s)
    trnsfrm_src = affine.dot(aug_src).T # dim: ((2 * 3) * (3 * len_s))^T = (len_s, 2)
    res_table = np.linalg.norm(trnsfrm_src[:, None] - pts_t[None, :], axis=2)
            
    return(np.min(res_table, axis=(0 if (len(pts_s) > len(pts_t)) else 1)),
           np.argmin(res_table, axis=(0 if (len(pts_s) > len(pts_t)) else 1)))


## use RANSAC to calculate affine transform between two groups of 2D points
## of different size
## ref: https://www.kaggle.com/code/victorvianaom/sift-and-ransac-algorithms/notebook
def GetAffine(pts_s, pts_t, max_trials=6000, res_thres=1):
    ## hyper parameters
    K = 3
    
    ## variables
    ret_inliers_num = 0
    ret_affine = np.eye(3, dtype=float)
    ret_inliers = None
    ret_registers = None
    
    ## start RANSAC
    for idx in range(max_trials):
        # randomly choose 3 points from src and dst, respectively
        indices1 = np.random.choice(len(pts_s), K, replace=False)
        indices_t = np.random.choice(len(pts_t), K, replace=False)
        for indices_s in permutations(indices1):
            affine = cv2.getAffineTransform(pts_s[indices_s, :].astype(np.float32),
                                            pts_t[indices_t, :].astype(np.float32)) # 2 * 3 matrix
            residuals, registers = GetResiduals(affine, pts_s, pts_t)
            if not(residuals is None):
                inliers = np.where(residuals < res_thres)
                inliers_num = len(inliers[0])
                
                ## update best affine matrix and inliers if number of inliers increase
                if (inliers_num > ret_inliers_num):
                    ret_inliers_num = inliers_num
                    ret_inliers = inliers
                    ret_affine = affine
                    ret_registers = registers
    
    # inverse register look-up table
    if (len(pts_s) > len(pts_t)):
        temp = (len(pts_s) - 1) * np.ones(len(pts_s), dtype=int)
        temp[ret_registers] = np.arange(len(pts_t))
        ret_registers = temp
    
    return ret_affine, ret_inliers, ret_registers


def match_relative_positions(points1, points2):
    """
    Match two sets of 2D points based on their relative positions.
    
    Parameters:
    points1 (np.ndarray): A Nx2 array of 2D points.
    points2 (np.ndarray): A Nx2 array of 2D points.
    
    Returns:
    indices (np.ndarray): The indices of points2 corresponding to points1.
    """
    # Compute the pairwise distance matrices for both sets of points
    dist_matrix1 = distance_matrix(points1, points1)
    dist_matrix2 = distance_matrix(points2, points2)
    
    # Compute the cost matrix based on the difference between distance matrices
    cost_matrix = np.linalg.norm(dist_matrix1[:, None] - dist_matrix2, axis=2)
    
    # Use Hungarian algorithm to find the best point correspondences
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    return col_ind


def Reorder(x, indices):
    """
    Reorder contours according to the new indices.
    
    Parameters:
    contours (list): A list of contours.
    indices (np.ndarray): The indices that map the contours to their new order.
    
    Returns:
    reordered_contours (list): The reordered list of contours.
    """
    reordered_x = [x[i] for i in indices]
    return reordered_x


## separate areas by green color and return contours and corresponding centers
def SegmentByGreen(image_path, clr_thres):  # Default fill color is red
    # Read the image
    img = cv2.imread(image_path)
    
    # Define the range of green color in RGB
    lower_green = np.array([0, 128, 0])  
    upper_green = np.array([0, 255, 0])
    
    thresh = cv2.bitwise_not(cv2.inRange(img, lower_green, upper_green))

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    num_blocks = len(contours)
    
    # Sort contours based on the centroid coordinates
    contours_sorted = sorted(contours, key=lambda c: (GetContourCenter(c)[1], GetContourCenter(c)[0]))
        
    
    centers = []
    for contour in contours_sorted:
        centers.append(GetContourCenter(contour))
    
    centers = np.vstack(centers)
    
    return centers, contours, num_blocks

## separate areas by black color and return contours and corresponding centers
def SegmentByBlack(image_path, clr_thres):  # Default fill color is red
    # Read the image
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold to get just the non-black parts
    _, thresh = cv2.threshold(gray, clr_thres, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    num_blocks = len(contours)
    
    # Sort contours based on the centroid coordinates
    contours_sorted = sorted(contours, key=lambda c: (GetContourCenter(c)[1], GetContourCenter(c)[0]))
        
    
    centers = []
    for contour in contours_sorted:
        centers.append(GetContourCenter(contour))
    
    centers = np.vstack(centers)
    
    return centers, contours, num_blocks
    

def FillColor(image_path, contours, show_idx=False):  # Default fill color is red    
    # Read the image
    img = cv2.imread(image_path)
    
    # Create an output image to draw and fill the contours
    output = np.zeros_like(img)
    
    # Loop over all contours and fill them with the specified color
    for i, contour in enumerate(contours):
        if (show_idx == True): # fill the contour by area color
            # print(contour)
            cntr = GetContourCenter(contour)
            fill_color = img[cntr[1], cntr[0]]
            fill_color = (int(fill_color[2]), int(fill_color[1]), int(fill_color[0]))
            # print(fill_color)
            # fill_color = (i + 1, i + 1, i + 1)
            
        else: # fill the contour by area index
            fill_color = (i + 1, i + 1, i + 1)
        
        cv2.drawContours(output, [contour], -1, fill_color, -1)  # -1 thickness fills the inside of the contour

        # Optional: Put numbers in the middle of the filled area
        if (show_idx == True):
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cx = int(M['m10']/M['m00'])
                cy = int(M['m01']/M['m00'])
                cv2.putText(output, str(i+1).zfill(3), (cx - 25, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

    return output, contour


##############
#### Main ####
##############
#### get and save block-index-mapping array ####
### old code
"""
output_img, num_blocks = SegmentByBlackAndFillColor(cond + "_" + sample_name, show_idx=False)  # Cyan fill
# plt.imshow(output_img)
print(f'number of blocks = {num_blocks}')

## build area_index to pixel index mapping
output_img = output_img[:, :, 0].reshape(-1)
idx_px_mapping = list()
for px_idx in range(len(output_img)):
    if (output_img[px_idx] > 0):
        idx_px_mapping.append([output_img[px_idx], px_idx])

## save block-index-mapping array
idx_px_mapping = np.vstack(idx_px_mapping)
idx_px_mapping = idx_px_mapping[idx_px_mapping[:, 0].argsort()]
# np.savetxt(cond + "_" + mask_name + ".txt", idx_px_mapping, fmt="%d", delimiter=',')
"""

if (cond == "synth_and_real"):
    #### get and save noted block-index-mask image
    synth_centers, synth_contours, synth_num_blocks = SegmentByBlack("./synth_" + sample_name, 1)
    real_centers, real_contours, real_num_blocks = SegmentByBlack("./real_" + sample_name, 10)

    # new_real_indices = match_relative_positions(synth_centers, real_centers)
    # new_real_indices, trans = register_2d_points(synth_centers, real_centers)
    # new_real_indices, trans, best_inliers = ransac_transform(synth_centers, real_centers)
    # affine, inliers, new_real_indices = GetAffine(synth_centers, real_centers)
    # best_inliers = len(inliers[0])

    real_to_synth_idx_map = np.loadtxt("./real_to_synth_idx_map.csv", dtype=int)
    real_to_synth_idx_map = real_to_synth_idx_map - 1


    # print(f"number of inliers = {best_inliers}")

    real_contours = Reorder(real_contours, real_to_synth_idx_map)

    noted_synth_output_img, _ = FillColor("./synth_" + sample_name, synth_contours, show_idx=True)  # Cyan fill
    cv2.imwrite("noted_synth_" + mask_name + ".png", cv2.cvtColor(noted_synth_output_img, cv2.COLOR_RGB2BGR))
    noted_real_output_img, _ = FillColor("./real_" + sample_name, real_contours, show_idx=True)  # Cyan fill
    cv2.imwrite("noted_real_" + mask_name + ".png", cv2.cvtColor(noted_real_output_img, cv2.COLOR_RGB2BGR))


    #### save synth block-index-mapping array
    synth_output, _ = FillColor("./synth_" + sample_name, synth_contours, show_idx=False)
    plt.imshow(synth_output)
    plt.show()

    ## build area_index to pixel index mapping
    synth_output = synth_output[:, :, 0].reshape(-1)
    idx_px_mapping = list()
    for px_idx in range(len(synth_output)):
        if (synth_output[px_idx] > 0):
            idx_px_mapping.append([synth_output[px_idx], px_idx])

    idx_px_mapping = np.vstack(idx_px_mapping)
    idx_px_mapping = idx_px_mapping[idx_px_mapping[:, 0].argsort()]
    np.savetxt("synth_" + mask_name + ".txt", idx_px_mapping, fmt="%d", delimiter=',')


    #### save real block-index-mapping array
    real_output, _ = FillColor("./real_" + sample_name, real_contours, show_idx=False)
    plt.imshow(real_output)
    plt.show()

    ## build area_index to pixel index mapping
    real_output = real_output[:, :, 0].reshape(-1)
    idx_px_mapping = list()
    for px_idx in range(len(real_output)):
        if (real_output[px_idx] > 0):
            idx_px_mapping.append([real_output[px_idx], px_idx])

    idx_px_mapping = np.vstack(idx_px_mapping)
    idx_px_mapping = idx_px_mapping[idx_px_mapping[:, 0].argsort()]
    np.savetxt("real_" + mask_name + ".txt", idx_px_mapping, fmt="%d", delimiter=',')


elif (cond == "noise"):
    noise_centers, noise_contours, noise_num_blocks = SegmentByGreen("./noise_" + sample_name, 10)
    noted_noise_output_img, _ = FillColor("./noise_" + sample_name, noise_contours, show_idx=True)  # Cyan fill
    cv2.imwrite("noted_noise_" + mask_name + ".png", cv2.cvtColor(noted_noise_output_img, cv2.COLOR_RGB2BGR))

    #### save noise-test block-index-mapping array
    noise_output, _ = FillColor("./noise_" + sample_name, noise_contours, show_idx=False)
    plt.imshow(noise_output)
    plt.show()

    ## build area_index to pixel index mapping
    noise_output = noise_output[:, :, 0].reshape(-1)
    idx_px_mapping = list()
    for px_idx in range(len(noise_output)):
        if (noise_output[px_idx] > 0):
            idx_px_mapping.append([noise_output[px_idx], px_idx])

    idx_px_mapping = np.vstack(idx_px_mapping)
    idx_px_mapping = idx_px_mapping[idx_px_mapping[:, 0].argsort()]
    np.savetxt("noise_" + mask_name + ".txt", idx_px_mapping, fmt="%d", delimiter=',')