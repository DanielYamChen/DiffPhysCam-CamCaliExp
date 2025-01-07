#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert RAW images obtained from SpinView to PNG images for visualization

@author: Bo-Hsun Chen
"""

import rawpy
import os
import glob
import cv2
import matplotlib.pyplot as plt
import numpy as np

raw_dir = "/home/bohsun/UW_Madison/Research/DiffCamExp/ExpData/RAW/old/"
png_dir = "/home/bohsun/UW_Madison/Research/DiffCamExp/ExpData/PNG/"

raw_paths = glob.glob(os.path.join(raw_dir, "*.raw"))
raw_paths.sort()

for raw_path in raw_paths:
# for raw_path in [raw_paths[18]]: # test
    img_name = raw_path.split(os.sep)[-1][:-4]
    raw = rawpy.imread(raw_path)
    
    img = raw.raw_image
    img = cv2.cvtColor(img, cv2.COLOR_BAYER_RG2BGR)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(png_dir + img_name + ".png", img)
    
    # test if png format changes RAW image data
    # png = cv2.imread(png_dir + img_name + ".png", cv2.IMREAD_UNCHANGED)
    # print(f"max(png), max(img), min(png), min(img) = {np.max(png)}, {np.max(img)}, {np.min(png)}, {np.min(img)}")




"""
#### test and viz ####
raw_path = raw_paths[56]
img_path = png_dir + raw_path.split(os.sep)[-1][:-4] + ".png"
img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img/65535.0)
plt.show()
"""
