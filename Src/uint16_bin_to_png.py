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
        image = cv2.flip(image, 0)
        
        return image



def ReadDepthFromFile(file_path):
    with open(file_path, 'rb') as file:
        # Read width, height, number of channels, and bit depth (each as uint16)
        width = int.from_bytes(file.read(2), byteorder='little')
        height = int.from_bytes(file.read(2), byteorder='little')
        num_chs = int.from_bytes(file.read(2), byteorder='little')
        bit_depth = int.from_bytes(file.read(2), byteorder='little')
        
        if (num_chs != 1):
            raise ValueError(f"Expected 1 channel, but got {num_chs}")
        
        # Calculate the total number of pixels
        total_pixels = width * height * num_chs
        
        # Read the map data
        depth_map = np.frombuffer(file.read(total_pixels * 4), dtype=np.float32)
        
        # Reshape the data to match the image dimensions
        depth_map = depth_map.reshape((height, width))
        depth_map = cv2.flip(depth_map, 0)
        
        return depth_map

#### arguments ####
# src_img_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/HMMWV_MystVillage/FrontCam/BIN/"
# dst_img_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/HMMWV_MystVillage/FrontCam/PNG/"
# src_depth_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/HMMWV_MystVillage/DepthCam/BIN/"
src_img_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/GetSceneRadiance/PHYS_CAM/BIN/"
dst_img_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/GetSceneRadiance/PHYS_CAM/PNG/"
src_depth_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/GetSceneRadiance/DEPTH_CAM/BIN/"
use_ROI = True
far_clip = 1e5 # [m]

src_img_paths = glob.glob(src_img_dir + "/**/*.bin", recursive=True)
src_img_paths.sort()

# for bin_path in bin_paths:
#     print(bin_path)


for src_img_path in src_img_paths:
# for bin_path in [bin_paths[8]]: # test
    img_name = src_img_path.split(os.sep)[-1][:-4]
    src_depth_path = os.path.join(src_depth_dir, img_name + ".bin")
    
    img = ReadImageFromFile(src_img_path)
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    
    depth = ReadDepthFromFile(src_depth_path)
    
    img[depth > far_clip, 0:4] = 0
    
    dst_img_path = os.path.join(dst_img_dir, img_name + ".png")
    if not os.path.exists(os.path.dirname(dst_img_path)):
        os.makedirs(os.path.dirname(dst_img_path))
    
    cv2.imwrite(dst_img_path, img)


## test and viz
# img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
# plt.imshow(img/65535.0)
# plt.show()

os.system('play -nq -t alsa synth {} sine {}'.format(sound_duration, sound_freq))
