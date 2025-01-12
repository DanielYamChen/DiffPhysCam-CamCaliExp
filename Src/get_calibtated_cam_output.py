#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Get output of the calibrated physics-based camera

@author: Bo-Hsun Chen
"""

import numpy as np
import glob
import os
import rawpy
import cv2
import matplotlib.pyplot as plt
import scipy
import importlib.util
import sys
import torch
from math import pi
import json

#############################
#### Function set starts ####
#############################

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
        
        return depth_map

###########################
#### Function set ends ####
###########################
#### static parameters ####
# focus_dists = [150, 300, 600, 1000, 1500, 2000] # [mm]
# depths = [150, 300, 600, 1000, 1500, 2000] # [mm]
focus_dists = [150, 300, 600, 1000, 2000] # [mm]
depths = [150, 300, 600, 1000, 2000] # [mm]
device ="cuda"
fig_dpi = 120
shrink_factor = 1
img_h = 1536 // shrink_factor
img_w = 2048 // shrink_factor
depth_map_h = 1536 // 2
depth_map_w = 2048 // 2

#### arguments ####
radiance_dir = "../Data/Synth/FINAL_PNG_v2/"
phys_cam_path = "../../MyDiffRecMC/models/cam_model.py"
expsr_cam_configs_path = "../Data/Synth/EXPSR_PNG/expsr_calibrate_table.json"

## switches
viz = 1
# cond = "expsr"
cond = "defocus"


#### import phys_cam model from MyDiffRecMC repo ####
spec = importlib.util.spec_from_file_location("phys_cam", phys_cam_path)
my_modules = importlib.util.module_from_spec(spec)
sys.modules["module.name"] = my_modules
spec.loader.exec_module(my_modules)

phys_cam = my_modules.PhysDiffCamera(img_h, img_w, 1234, 'cuda')

focal_length = 0.005 # [m]
pixel_size = 3.45e-6 # [m]
near_clip = 0.01 # [m]
far_clip = 100 # [m]

rgb_QEs = np.array([0.37465, 0.51765, 0.84225], dtype=float)

gain_params = {
    'defocus_gain': 0.8,
    'defocus_bias': 0.,
    'vignet_gain': 0.483918,
    'aggregator_gain': 1.0e8, # proportional gain of illumination aggregation, [1/1]
    'expsr2dv_gains': [1., 1., 1.],
    'expsr2dv_biases': [0.033242, 0.049619, 0.096618],
    'expsr2dv_gamma': 0.,
    'expsr2dv_crf_type': 'linear',
    'max_CoC': 21,
}

noise_amp = 0.40
noise_params = {
    'dark_currents': [0.000128028, 0.000277814, 0.000558713], # dark currents and hot-pixel noises, [electron/sec]
    'noise_gains': [noise_amp * 0.001825120, noise_amp * 0.002152930, noise_amp * 0.003189840], # temporal noise gains, [1/1]
    'STD_reads':   [noise_amp * 2.36696e-05, noise_amp * 3.71926e-05, noise_amp * 7.36463e-05], # STDs of FPN and readout noises, [electron]
    'FPN_rng_seed': 1234, # seed of random number generator for readout and FPN noises
}

box_inside_len = 1.0 # [m]
scene_center = np.array([box_inside_len/2, 0., box_inside_len/2])
nominal_light_center_posi = np.array([0.250, 0.275, box_inside_len])
max_scene_light = 1800 * 0.10 / np.sum((scene_center - nominal_light_center_posi)**2) # [lux = lumen/m^2]

## lens parameters (Arducam LN042 5mm lens)
hFOV = hFOV = 55.7 * pi / 180.0 # [rad]
sensor_width = 2 * focal_length * np.tan(hFOV / 2) # [m]

phys_cam.BuildVignetMask(sensor_width, focal_length) 
phys_cam.artifact_switches = {
    "vignetting": True,
    "defocus_blur": True,
    "aggregate": True,
    "add_noise": True,
    "expsr2dv": True,
}

phys_cam.SetModelParameters(sensor_width, pixel_size, max_scene_light, rgb_QEs, gain_params, noise_params)

if (cond == "expsr"):

    with open(expsr_cam_configs_path) as json_file:
        cam_configs_dict = json.load(json_file)

    radiance_name = "radiance_expsr_after.png"
    depth_map_name = "depth_expsr_after.bin"
    
    ## read synthetic radiance and depth map
    radiance = cv2.imread(radiance_dir + radiance_name, cv2.IMREAD_UNCHANGED)
    radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
    radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
    if (img_h < radiance.shape[0]):
        radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    
    depth_map = ReadDepthFromFile(radiance_dir + depth_map_name) # [m]
    depth_map = cv2.flip(depth_map, 0)
    depth_map[depth_map < near_clip] = 0.
    depth_map[depth_map > far_clip] = 0.
    if (depth_map_h < depth_map.shape[0]):
        depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
    
        
    for cam_config_idx in range(cam_configs_dict["length"]):
    # for cam_config_idx in range(5): # debug
        
        cam_config = {"focal_length": 0.005, "focus_dist": 1.000}
        cam_config["aperture_num"] = cam_configs_dict[str(cam_config_idx)]['N']
        cam_config["expsr_time"] = cam_configs_dict[str(cam_config_idx)]['expsr_time'] / 1000.0
        ISO_str = str(cam_configs_dict[str(cam_config_idx)]['ISO']).zfill(2)
        
        ### debug
        # ISO_str = "06"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.256, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_str = "39"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.008, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 1.024, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.256, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.128, "focal_length": 0.005, "focus_dist": 1.000}
        
        
        cam_config["ISO"] = np.power(10, (int(ISO_str) / 20.0)) * 100.0
        
        # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
        cam_ctrl_params = [
            cam_config["aperture_num"], cam_config["expsr_time"],
            cam_config["ISO"], cam_config["focal_length"],
            cam_config["focus_dist"]
        ]
        
        sparse_tensor, defocus_D_map = phys_cam.GetSparseTensor(
            depth_map,
            cam_config,
        )
        
        img = phys_cam(
            torch.tensor(radiance).unsqueeze(0).to(device),
            [sparse_tensor.to(device)],
            torch.tensor([cam_ctrl_params], dtype=torch.float32),
            depth_map_h, depth_map_w,
        )[0].cpu().numpy()
        
        img = np.round(img * 65535.0).astype(np.uint16)
        
        ## save output image
        aptr_num_str = str(int(cam_config["aperture_num"] * 10)).zfill(3)
        expsr_time_str = str(int(cam_config["expsr_time"] * 1000)).zfill(4)
        img_name = f"N_{aptr_num_str}_ISO_{ISO_str}_t_{expsr_time_str}.png"
        assert(cv2.imwrite(
            radiance_dir + img_name,
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
        )), f"failed to save to {radiance_dir + img_name}"
        
        
elif (cond == "defocus"):
    for focus_dist_idx in range(len(focus_dists)):
    # for focus_dist_idx in [0]: # debug
        
        focus_dist = focus_dists[focus_dist_idx]
        # print(f"{cond} defocus diameters of U = {focus_dist} mm: [mm]")
        
        for depth_idx in range(len(depths)):
        # for depth_idx in [2]: # debug
            
            depth = depths[depth_idx]
            
            # read and convert image to GRAY image
            radiance_name = "radiance_d_" + str(depth).zfill(4) + "_after.png"
            depth_map_name = "depth_d_" + str(depth).zfill(4) + "_after.bin"
            
            ## read synthetic radiance and depth map
            radiance = cv2.imread(radiance_dir + radiance_name, cv2.IMREAD_UNCHANGED)
            assert(radiance is not None), f"failed to read {radiance_dir + radiance_name}"
            
            radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
            radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
            if (img_h < radiance.shape[0]):
                radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            
            depth_map = ReadDepthFromFile(radiance_dir + depth_map_name) # [m]
            depth_map = cv2.flip(depth_map, 0)
            depth_map[depth_map < near_clip] = 0.
            depth_map[depth_map > far_clip] = 0.
            if (depth_map_h < depth_map.shape[0]):
                depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
            
            cam_config = {
                "aperture_num": 1.6,
                "expsr_time": 0.089472,
                "ISO": 100,
                "focal_length": 0.005,
                "focus_dist": focus_dist / 1000.0, # [m]
            }
            # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
            cam_ctrl_params = [
                cam_config["aperture_num"], cam_config["expsr_time"],
                cam_config["ISO"], cam_config["focal_length"],
                cam_config["focus_dist"]
            ]
            
            sparse_tensor, defocus_D_map = phys_cam.GetSparseTensor(
                depth_map,
                cam_config,
            )
            
            img = phys_cam(
                torch.tensor(radiance).unsqueeze(0).to(device),
                [sparse_tensor.to(device)],
                torch.tensor([cam_ctrl_params], dtype=torch.float32),
                depth_map_h, depth_map_w,
            )[0].cpu().numpy()
            
            img = np.round(img * 65535.0).astype(np.uint16)
            
            ## save output image
            focus_dist_str = str(focus_dist).zfill(4)
            depth_str = str(depth).zfill(4)
            img_name = f"U_{focus_dist_str}_d_{depth_str}.png"
            assert(cv2.imwrite(
                radiance_dir + img_name,
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            )), f"failed to save to {radiance_dir + img_name}"
        
    





