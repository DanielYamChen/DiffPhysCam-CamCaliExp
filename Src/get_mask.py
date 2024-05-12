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

mask_name = "mask.txt"

raw_dir = "../Data/RAW/"
num_cluster = 6 * 4 + 3 + 2
shrink_factor = 4

## separate areas by black color
def segment_and_fill_by_black_color(image_path, show_idx=False):  # Default fill color is red
    # Read the image
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold to get just the non-black parts
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    num_blocks = len(contours)
    
    # Create an output image to draw and fill the contours
    output = np.zeros_like(img)

    # Loop over all contours and fill them with the specified color
    for i, contour in enumerate(contours):
        
        if (show_idx == True): # fill the contour by area color
            # print(contour)
            cntr = np.mean(contour.reshape(-1, 2), axis=0).astype(int)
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
                cv2.putText(output, str(i+1), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    return output, num_blocks, contour

#### Usage ####
'''
output_img, num_blocks = segment_and_fill_by_black_color("./sample.png", show_idx=False)  # Cyan fill
# plt.imshow(output_img)
print(num_blocks)

#### build area_index to pixel index mapping
output_img = output_img[:, :, 0].reshape(-1)
idx_px_mapping = list()
for px_idx in range(len(output_img)):
    if (output_img[px_idx] > 0):
        idx_px_mapping.append([output_img[px_idx], px_idx])


idx_px_mapping = np.vstack(idx_px_mapping)
idx_px_mapping = idx_px_mapping[idx_px_mapping[:, 0].argsort()]
# np.savetxt(mask_name, idx_px_mapping, fmt="%d", delimiter=',')
'''

noted_output_img, num_blocks, contour = segment_and_fill_by_black_color("./sample.png", show_idx=True)  # Cyan fill
cv2.imwrite("./noted_mask.png", cv2.cvtColor(noted_output_img, cv2.COLOR_RGB2BGR))


'''
raw = rawpy.imread("sample.png")
img = raw.raw_image
img_w = img.shape[1]
img_h = img.shape[0]
img = cv2.cvtColor(img, cv2.COLOR_BAYER_RG2BGR)
img = (img / 65535.0).astype(np.float32)

#### pre-processing
# img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
img = cv2.resize(img, (int(img_w/shrink_factor), int(img_h/shrink_factor)), cv2.INTER_AREA)

#### Do K-means
kmeans_model = KMeans(n_clusters=num_cluster)
kmeans_img = kmeans_model.fit(img.reshape(-1, 3))

#### visualization ####
## paint clustered pixels with their associated cluster-center colors
clustered_img = np.zeros(img.reshape(-1, 3).shape, dtype=np.float32)
for cluster_idx in np.unique(kmeans_img.labels_):
    clustered_img[kmeans_img.labels_==cluster_idx, :] = kmeans_img.cluster_centers_[cluster_idx]

clustered_img = clustered_img.reshape(img.shape)
clustered_img = cv2.resize(img, (img_w, img_h), cv2.INTER_AREA)

plt.imshow(clustered_img)

#### save the mask ####
clustered_img = (clustered_img * 255.0).astype(np.uint8)
cv2.imwrite(mask_name, cv2.cvtColor(clustered_img, cv2.COLOR_RGB2BGR))
'''




