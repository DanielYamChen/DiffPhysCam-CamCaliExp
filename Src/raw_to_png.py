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

raw_dir = "../Data/BLUR_RAW/"
png_dir = "../Data/BLUR_PNG/"

raw_paths = glob.glob(os.path.join(raw_dir, "*.raw"))
raw_paths.sort()

for raw_path in raw_paths:
    img_name = raw_path.split(os.sep)[-1][:-4]
    raw = rawpy.imread(raw_path)
    img = raw.raw_image
    img = cv2.cvtColor(img, cv2.COLOR_BAYER_RG2BGR)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(png_dir + img_name + ".png", img)

"""
#### test and viz ####
raw_path = raw_paths[56]
img_path = png_dir + raw_path.split(os.sep)[-1][:-4] + ".png"
img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img/65535.0)
plt.show()
"""
