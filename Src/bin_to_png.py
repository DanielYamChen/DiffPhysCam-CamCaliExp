#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert specially-formatted BIN images from Chrono to PNG images for visualization

@author: Bo-Hsun Chen
"""

import os
import glob
import cv2
import matplotlib.pyplot as plt
import numpy as np

sound_duration = 0.3  # seconds
sound_freq = 440  # Hz

## read images from bin files
def ReadImageFromFile(file_path):
    with open(file_path, 'rb') as file:
        # Read width, height, number of channels, and bit depth (each as uint16)
        width = int.from_bytes(file.read(2), byteorder='little')
        height = int.from_bytes(file.read(2), byteorder='little')
        num_ch = int.from_bytes(file.read(2), byteorder='little')
        bit_depth = int.from_bytes(file.read(2), byteorder='little')
        
        # Calculate the total number of pixels
        total_pixels = width * height * num_ch
        
        # Read the image data
        image_data = np.frombuffer(file.read(total_pixels * 2), dtype=np.uint16)
        
        # Reshape the data to match the image dimensions
        image = image_data.reshape((height, width, num_ch))
        
        return image


#### arguments ####
bin_dir = "/home/bohsun/UW_Madison/Research/build_chrono_internal/bin/PHYS_CAM_CALIBRATE/phys_cam/BIN/"
png_dir = "/home/bohsun/UW_Madison/Research/build_chrono_internal/bin/PHYS_CAM_CALIBRATE/phys_cam/PNG/"

bin_paths = glob.glob(bin_dir + "/**/*.bin", recursive=True)
bin_paths.sort()

# for bin_path in bin_paths:
#     print(bin_path)


for bin_path in bin_paths:
# for bin_path in [bin_paths[8]]: # test
    img_name = bin_path.split(os.sep)[-1][:-4]
    img = ReadImageFromFile(bin_path)
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    img = cv2.flip(img, 0)
    
    png_path = bin_path.replace(bin_dir, png_dir)
    png_path = png_path[:-4] + ".png"
    if not os.path.exists(os.path.dirname(png_path)):
        os.makedirs(os.path.dirname(png_path))
    
    cv2.imwrite(png_path, img)


## test and viz
# img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
# plt.imshow(img/65535.0)
# plt.show()

os.system('play -nq -t alsa synth {} sine {}'.format(sound_duration, sound_freq))
