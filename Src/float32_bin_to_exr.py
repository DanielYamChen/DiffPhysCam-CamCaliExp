#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert specially-formatted BIN depth maps generated from Chrono to EXR images

@author: Bo-Hsun Chen
"""

import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import glob
import cv2
import matplotlib.pyplot as plt
import numpy as np

sound_duration = 0.3  # seconds
sound_freq = 440  # Hz

## read images from bin files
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

#### Arguments ####
src_depth_dir = "/home/bohsun/UW_Madison/Research/DiffPhysCam_Data/NovelViewSynthesis_Data/SimScene03/DepthMaps_wo_ground/"
dst_depth_dir = src_depth_dir
far_clip = 999 # [m]

src_depth_paths = glob.glob(src_depth_dir + "*.bin")
src_depth_paths.sort()

# for bin_path in bin_paths:
#     print(bin_path)


for src_depth_path in src_depth_paths:
# for src_depth_path in [src_depth_paths[8]]: # debug
    depth_name = src_depth_path.split(os.sep)[-1][:-4]
    depth = ReadDepthFromFile(src_depth_path)
    
    
    depth[depth > far_clip] = 0
    
    dst_depth_path = os.path.join(dst_depth_dir, depth_name + ".exr")
    assert(cv2.imwrite(
        dst_depth_path,
        depth
    )), f"Failed to save to {dst_depth_path}"
    
    assert(cv2.imwrite(
        dst_depth_path[:-3] + "png",
        ((depth / depth.max()) * 65535.0).astype(np.uint16),
    )), f"Failed to save to {dst_depth_path[:-3] + 'png'}"

# os.system('play -nq -t alsa synth {} sine {}'.format(sound_duration, sound_freq))
