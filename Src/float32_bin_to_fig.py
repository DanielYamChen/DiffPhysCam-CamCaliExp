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
import matplotlib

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


#### arguments ####
bin_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/HMMWV_MystVillage/DepthCam/BIN/"
fig_dir = "/home/bohsun/UW_Madison/Research/build_my_chrono_wisc/bin/HMMWV_MystVillage/DepthCam/FIG/"
near_clip = 1e-6 # [m]
far_clip = 1e5 # [m]

bin_paths = glob.glob(bin_dir + "/**/*.bin", recursive=True)
bin_paths.sort()

# for bin_path in bin_paths:
#     print(bin_path)


for bin_path in bin_paths:
# for bin_path in [bin_paths[7]]: # debug
    img_name = bin_path.split(os.sep)[-1][:-4]
    depth_map = ReadDepthFromFile(bin_path) # [m]
    
    depth_map[depth_map < near_clip] = np.nan
    depth_map[depth_map > far_clip] = np.nan
    
    fig_path = bin_path.replace(bin_dir, fig_dir)
    fig_path = fig_path[:-4] + ".png"
    if not os.path.exists(os.path.dirname(fig_path)):
        os.makedirs(os.path.dirname(fig_path))
    
    cmap = matplotlib.colormaps.get_cmap('plasma')
    cmap.set_bad(color='black')
    plt.figure(dpi=400)
    plt.imshow(depth_map, cmap=cmap, vmin=np.nanmin(depth_map), vmax=np.nanmax(depth_map)) 
    plt.axis('off')
    plt.colorbar(orientation='horizontal', pad=0.01, shrink=0.70)
    
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    
    # plt.show()

    # cv2.imwrite(png_path, img)

## test and viz
# img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
# plt.imshow(img/65535.0)
# plt.show()

os.system('play -nq -t alsa synth {} sine {}'.format(sound_duration, sound_freq))
