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
        depth_map = cv2.flip(depth_map, 0)

        return depth_map

###########################
#### Function set ends ####
###########################
#### static parameters ####
# focus_dists = [150, 300, 600, 1000, 1500, 2000] # [mm]
# depths = [150, 300, 600, 1000, 1500, 2000] # [mm]

device ="cuda"
fig_dpi = 120
# shrink_factor = 1

#### arguments ####

phys_cam_path = "../../MyDiffRecMC/models/cam_model.py"
phys_cam_model_params_path = "../../MyDiffRecMC/sim_cam_model_params.json"
## switches


# cond = "expsr_cali"
# cond = "defocus_cali"
# cond = "sim_scene_01"
# cond = "sim_scene_02"
# cond = "sim_scene_03"
cond = "sim_experiment"

if (cond in ["expsr_cali", "defocus_cali"]):
    
    radiance_dir = "../Data/Synth/FINAL_PNG_v2/"

    img_h = 1536
    img_w = 2048
    depth_map_h = 1536 // 2
    depth_map_w = 2048 // 2

    box_inside_len = 1.0 # [m]
    scene_center = np.array([box_inside_len/2, 0., box_inside_len/2])
    nominal_light_center_posi = np.array([0.250, 0.275, box_inside_len])
    max_scene_light = 1800 * 0.10 / np.sum((scene_center - nominal_light_center_posi)**2) # [lux = lumen/m^2]

elif (cond in ["sim_scene_01", "sim_scene_02", "sim_scene_03"]):
    
    img_h = 768
    img_w = 1024
    depth_map_h = 768
    depth_map_w = 1024

    max_scene_light = 400
    
    radiance_dir = f"../Data/Synth/{cond.upper()}/"
    cam_trnsfrm_table_path = "/home/bohsun/UW_Madison/Research/MyDiffRecMC/sim_cam_trnsfrm_table.json"
    dst_trnsfrms_and_configs_dir = "/home/bohsun/UW_Madison/Research/MyDiffRecMC/data/sim_scenes/"
    # dst_img_dir = "../Data/Synth/Debug/"
    dst_img_dir = f"../Data/Synth/{cond.upper()}/"
    dst_defocus_tensor_dir = "/home/bohsun/UW_Madison/Research/MyDiffRecMC/data/sim_scenes/defocus_matrices_wo_ground_3/"
    
    ## procedure options
    generate_img = 1

    ## saving switches
    save_imgs = 1
    save_defocus_tensor = 1
    save_configs_json = 1
    
    viz = 0

elif (cond in ["sim_experiment"]):
    
    img_h = 768
    img_w = 1024
    depth_map_h = 768
    depth_map_w = 1024

    max_scene_light = 20000 * 0.10 / np.sum(np.array([0.825, 0., 0.825])**2) # [lux = lumen/m^2]
    
    radiance_dir = "../Data/Synth/SimExperiment/Radiance/"
    depth_dir = "../Data/Synth/SimExperiment/Depth/"
    dst_img_dir = "../Data/Synth/SimExperiment/Img/"
    
    ## saving switches
    save_imgs = 0
    
    viz = 1

#### import phys_cam model from MyDiffRecMC repo ####
spec = importlib.util.spec_from_file_location("phys_cam", phys_cam_path)
my_modules = importlib.util.module_from_spec(spec)
sys.modules["module.name"] = my_modules
spec.loader.exec_module(my_modules)

phys_cam = my_modules.PhysDiffCamera(img_h, img_w, 1234, 'cuda')
with open(phys_cam_model_params_path) as json_file:
    cam_params = json.load(json_file)

noise_amp = 0.40
near_clip = 0.005 # [m]
# far_clip = 100 # [m]
far_clip = 1e4 # [m]

pixel_size = cam_params["pixel_size"] # [m]
rgb_QEs = np.array(cam_params["rgb_QEs"], dtype=float)
gain_params = cam_params["gain_params"]
noise_params = cam_params["noise_params"]
noise_params["noise_gains"] = noise_amp * np.array(noise_params["noise_gains"], dtype=float)
noise_params["STD_reads"] = noise_amp * np.array(noise_params["STD_reads"], dtype=float)

## lens parameters (Arducam LN042 5mm lens)
focal_length = cam_params["focal_length"] # [m]
hFOV = cam_params["hFOV"] * pi / 180.0 # [rad]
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

if (cond == "expsr_cali"):

    expsr_cam_configs_path = "../Data/Synth/EXPSR_PNG/expsr_calibrate_table.json"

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
    
    depth_map[depth_map < near_clip] = 0.
    depth_map[depth_map > far_clip] = 0.
    if (depth_map_h < depth_map.shape[0]):
        depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
    
        
    for cam_config_idx in range(cam_configs_dict["length"]):
    # for cam_config_idx in range(5): # debug
        
        cam_config = {"focal_length": 0.005, "focus_dist": 1.000}
        cam_config["aperture_num"] = cam_configs_dict[str(cam_config_idx)]['N']
        cam_config["expsr_time"] = cam_configs_dict[str(cam_config_idx)]['expsr_time'] / 1000.0
        ISO_dB_str = str(cam_configs_dict[str(cam_config_idx)]['ISO']).zfill(2)
        
        ### debug
        # ISO_dB_str = "06"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.256, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "39"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.008, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 1.024, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.256, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.128, "focal_length": 0.005, "focus_dist": 1.000}
        
        
        cam_config["ISO"] = np.power(10, (int(ISO_dB_str) / 20.0)) * 100.0
        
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
        )[0].detach().cpu().numpy()
        
        img = np.round(img * 65535.0).astype(np.uint16)
        
        ## save output image
        aptr_num_str = str(int(cam_config["aperture_num"] * 10)).zfill(3)
        expsr_time_str = str(int(cam_config["expsr_time"] * 1000)).zfill(4)
        img_name = f"N_{aptr_num_str}_ISO_{ISO_dB_str}_t_{expsr_time_str}.png"
        assert(cv2.imwrite(
            radiance_dir + img_name,
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
        )), f"failed to save to {radiance_dir + img_name}"
        
        
elif (cond == "defocus_cali"):
    
    focus_dists = [150, 300, 600, 1000, 2000] # [mm]
    depths = [150, 300, 600, 1000, 2000] # [mm]

    for focus_dist_idx in range(len(focus_dists)):
    # for focus_dist_idx in [0]: # debug
        
        focus_dist = focus_dists[focus_dist_idx]
        # print(f"{cond} defocus diameters of U = {focus_dist} mm: [mm]")
        
        for depth_idx in range(len(depths)):
        # for depth_idx in [2]: # debug
            
            depth = depths[depth_idx]
            
            # read image and depth map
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
            )[0].detach().cpu().numpy()
            
            img = np.round(img * 65535.0).astype(np.uint16)
            
            ## save output image
            focus_dist_str = str(focus_dist).zfill(4)
            depth_str = str(depth).zfill(4)
            img_name = f"U_{focus_dist_str}_d_{depth_str}.png"
            assert(cv2.imwrite(
                radiance_dir + img_name,
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            )), f"failed to save to {radiance_dir + img_name}"


elif (cond in ["sim_scene_01", "sim_scene_02", "sim_scene_03"]):
    
    # radius = 2.65 * 1.414 # [m]
    radius = 0.88 * 1.414 # [m]
    
    if (cond in ["sim_scene_01", "sim_scene_03"]):
        sun_azis = ["000", "090", "180"] # [deg]
        sun_polar = "045" # [deg]
    elif (cond in ["sim_scene_02"]):
        sun_azis = ["045", "135", "315"] # [deg]
        sun_polar = "082" # [deg]
        
    polar_angles = [ # [deg]
        "040",
        "055",
        "070",
        "085",
        "000",
    ]
    num_polar_angles = len(polar_angles)
    num_azi_angles_list = [
        20, 
        24,
        24,
        30,
        1, # top view
        # 4, # debug
        # 4, # debug
        # 4, # debug
        # 5, # debug
        # 1, # top view
    ]
    aperture_nums = [
        2.0,
        2.0,
        1.6,
        1.6,
        2.0,
    ]
    focus_dist_dicts = [ # [m]
        {"middle": radius},
        {"middle": radius},
        # {"near": 1.58, "far": 5.07},
        # {"near": 1.77, "far": 5.27},
        {"near": 0.52, "far": 1.67},
        {"near": 0.58, "far": 1.74},
        {"middle": radius},
    ]
    expsr_times = [ # [ms]
        128,
        256,
        512,
    ]
    assert (num_polar_angles == len(num_azi_angles_list)), "num_polar_angles != len(num_azi_angles_list)"
    assert (num_polar_angles == len(aperture_nums)), "num_polar_angles != len(aperture_nums)"
    assert (num_polar_angles == len(focus_dist_dicts)), "num_polar_angles != len(focus_dist_dicts)"
    
    num_gt_imgs = np.sum([
        num_azi_angles_list[polar_idx] * len(focus_dist_dicts[polar_idx]) for polar_idx in range(num_polar_angles)
    ])
    num_gt_imgs *= len(sun_azis) * len(expsr_times)
    #### build cam transform dict
    with open(cam_trnsfrm_table_path) as json_file:
        cam_trnsfrm_table = json.load(json_file)
    
    cam_trnsfrm_dict = {}
    for key, value in cam_trnsfrm_table.items():
        if (not isinstance(value, int)):
            cam_trnsfrm_dict[value["name"]] = value["trnsfrm"]
        
    del cam_trnsfrm_table
    
    trnsfrms_and_configs_all = []
    img_name_prefixes = []
    img_idx = 0
    for polar_idx in range(num_polar_angles):
    # for polar_idx in [3]: # debug
        
        polar_str = polar_angles[polar_idx]
        num_azi_angles = num_azi_angles_list[polar_idx]
        
        for azi_idx in range(num_azi_angles):
        # for azi_idx in [12]: # debug
            
            azi_str = str(360 * (azi_idx) // num_azi_angles).zfill(3)
            
            depth_map_name = f"depth_polar_{polar_str}_azi_{azi_str}.bin"
            if (generate_img):
                depth_map = ReadDepthFromFile(radiance_dir + depth_map_name) # [m]
                depth_map[depth_map < near_clip] = 0.
                depth_map[depth_map > far_clip] = 0.
                depth_map = depth_map / 1
                if (depth_map_h < depth_map.shape[0]):
                    depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
                
            
            for focus_dist_key, focus_dist_value in focus_dist_dicts[polar_idx].items():
                defocus_tensor_name = f"polar_{polar_str}_azi_{azi_str}_U_{focus_dist_key}.npz"
                if (generate_img):
                    defocus_tensor, defocus_D_map = phys_cam.GetSparseTensor(
                        depth_map,
                        {
                            "focal_length": focal_length,
                            # "focus_dist": focus_dist_value,
                            "focus_dist": focus_dist_value/1,
                            "aperture_num": aperture_nums[polar_idx]
                        },
                    )
                    if (save_defocus_tensor):
                        np.savez_compressed(
                            os.path.join(dst_defocus_tensor_dir, defocus_tensor_name),
                            indices=defocus_tensor.indices().numpy(),
                            values=defocus_tensor.values().numpy(),
                            shape=defocus_tensor.shape,
                        )
                    pass
                pass

                for sun_azi in sun_azis:
                # for sun_azi in ["000"]: # debug
                    
                    ## read synthetic radiance and depth map
                    if (generate_img):
                        radiance_name = f"radiance_sun_{sun_azi}_polar_{polar_str}_azi_{azi_str}.png"
                        radiance = cv2.imread(radiance_dir + radiance_name, cv2.IMREAD_UNCHANGED)
                        assert(radiance is not None), f"failed to read {radiance_dir + radiance_name}"
                        
                        radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
                        radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
                        if (img_h < radiance.shape[0]):
                            radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                        
                    pass
                
                    for expsr_time in expsr_times:
                        # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
                        cam_ctrl_params = [
                            aperture_nums[polar_idx],
                            expsr_time / 1000.0,
                            100.0,
                            focal_length,
                            # focus_dist_value,
                            focus_dist_value/1,
                        ]
                        if (generate_img):
                            img = phys_cam(
                                torch.tensor(radiance).unsqueeze(0).to(device),
                                [defocus_tensor.to(device)],
                                torch.tensor([cam_ctrl_params], dtype=torch.float32),
                                depth_map_h, depth_map_w,
                            )[0].detach().cpu().numpy()
                            img = np.concatenate((img, np.ones((img.shape[0], img.shape[1], 1), dtype=float)), axis=2)
                            img[depth_map < 1e-6, 0:4] = 0
                            
                            if (viz):
                                plt.figure(dpi=fig_dpi)
                                plt.imshow(img)
                                plt.show()
                            pass
                        pass
                            
                        img_name = f"sun_{sun_azi}_polar_{polar_str}_azi_{azi_str}_U_{focus_dist_key}_t_{str(str(expsr_time).zfill(4))}.png"
                        img_name_prefix = f"sun_{sun_azi}_polar_{polar_str}_azi_{azi_str}"
                        if (img_name_prefix not in img_name_prefixes):
                            img_name_prefixes.append(img_name_prefix)
                        
                        if (viz):
                            print(img_name[:-4])
                            
                        trnsfrms_and_configs_all.append({
                            "img_name": img_name,
                            "trnsfrm": cam_trnsfrm_dict[f"polar_{polar_str}_azi_{azi_str}"],
                            "cam_ctrl_params": cam_ctrl_params,
                            "defocus_mtrx_name": defocus_tensor_name[:-4],
                            "envmap_name": f"envmap_{sun_azi}_{sun_polar}_nvDiffRec",
                        })
                        
                        ## save output image
                        if (generate_img and save_imgs):
                            img = np.round(img * 65535.0).astype(np.uint16)
                            assert(cv2.imwrite(
                                os.path.join(dst_img_dir, img_name),
                                cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA),
                            )), f"failed to save to {radiance_dir + img_name}"
                        pass
                        
                        ## print log
                        if ((img_idx + 1) % 10 == 0 or img_idx == 0):
                            print(f"g.t. Img [{img_idx+1}/{num_gt_imgs}] created")
                        img_idx += 1
                    pass
                pass
            pass
        pass
    pass
    img_name_prefixes.sort()
    trnsfrms_and_configs_all.sort(key=lambda item: item["img_name"])

    #### devide into train and test json file
    divisor = 3
    train_remainders = [0, 1]
    test_remainders = [2]
    train_img_name_prefixes = []
    test_img_name_prefixes = []
    for img_name_prefix_idx in range(len(img_name_prefixes)):
        if (img_name_prefix_idx % divisor) in train_remainders:
            train_img_name_prefixes.append(img_name_prefixes[img_name_prefix_idx])
        
        elif (img_name_prefix_idx % divisor) in test_remainders:
            test_img_name_prefixes.append(img_name_prefixes[img_name_prefix_idx])
    
    dataset_types = ["train", "test"]
    train_trnsfrms_and_configs_json = {}
    test_trnsfrms_and_configs_json = {}
    for dataset_type in dataset_types:
        dst_json_path = os.path.join(dst_trnsfrms_and_configs_dir, "trnsfrms_and_configs_" + dataset_type + ".json")
        img_name_prefixes = globals()[f"{dataset_type}_img_name_prefixes"]
        trnsfrms_and_configs_json = {}
        trnsfrms_and_configs_json["fov_x"] = 64.61874824610845 * pi/180.0 # [rad]
        trnsfrms_and_configs_json["frames"] = {}
        img_idx = 0
        for trnsfrms_and_config in trnsfrms_and_configs_all:
            if trnsfrms_and_config["img_name"][:25] in img_name_prefixes:
                trnsfrms_and_configs_json["frames"][img_idx] = trnsfrms_and_config
                img_idx += 1
            pass
        pass
        
        globals()[f"{dataset_type}_trnsfrms_and_configs_json"] = trnsfrms_and_configs_json
        
        if (save_configs_json):
            with open(dst_json_path, "w") as outfile: 
                json.dump(trnsfrms_and_configs_json, outfile, indent=4)
        pass
    pass
    

if (cond == "sim_experiment"):

    radiance_paths = glob.glob(os.path.join(radiance_dir, "*.png"))
    radiance_paths.sort(key=lambda x: int(x.split('_')[-1][:-4]))

    # for radiance_path in radiance_paths:
    for radiance_path in [radiance_paths[185]]: # debug
        img_name = ('_').join(radiance_path.split(os.sep)[-1].split('_')[1:])
        
        ## read synthetic radiance and depth map
        radiance = cv2.imread(radiance_dir + "radiance_" + img_name, cv2.IMREAD_UNCHANGED)
        assert (radiance is not None), f"failed to save to {radiance_dir + 'radiance_' + img_name}"
        radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
        radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
        if (img_h < radiance.shape[0]):
            radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        
        depth_map = ReadDepthFromFile(depth_dir + "depth_" + img_name[:-4] + ".bin") # [m]
        
        depth_map[depth_map < near_clip] = 0.
        depth_map[depth_map > far_clip] = 0.
        depth_map /= 24.0
        if (depth_map_h < depth_map.shape[0]):
            depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
        
        # at Frame 185, focus_dist: 0.5 m to 2.0 m, taking 60 frames
        # at Frame 185, focus_dist: 2.0 m to 0.5 m, taking 60 frames
        cam_config = {"aperture_num": 2.828, "expsr_time": 0.256, "ISO": 100.0, "focal_length": 0.005, "focus_dist": 0.5}
        # ISO_dB_str = "39"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.008, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 1.024, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.256, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.128, "focal_length": 0.005, "focus_dist": 1.000}
            
        # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
        cam_ctrl_params = []
        for key in ["aperture_num", "expsr_time", "ISO", "focal_length", "focus_dist"]:
            cam_ctrl_params.append(cam_config[key])
        
        defocus_tensor, defocus_D_map = phys_cam.GetSparseTensor(depth_map, cam_config)
        # defocus_D_map = defocus_D_map.astype(float) / gain_params["max_CoC"]
        # defocus_D_map = cv2.resize(defocus_D_map, (img_w, img_h), cv2.INTER_LINEAR)
        
        img = phys_cam(
            torch.tensor(radiance).unsqueeze(0).to(device),
            [defocus_tensor.to(device)],
            torch.tensor([cam_ctrl_params], dtype=torch.float32),
            depth_map_h, depth_map_w,
        )[0].detach().cpu().numpy()
        
        if (viz):
            plt.figure(dpi=fig_dpi)
            plt.imshow(img)
            plt.tight_layout()
            plt.axis("off")
            plt.show()
            
            plt.figure(dpi=fig_dpi)
            plt.imshow(defocus_D_map, cmap='plasma')
            plt.tight_layout()
            plt.axis("off")
            plt.colorbar(orientation='horizontal', pad=0.01, shrink=0.70)
            plt.show()
        
        ## save output image
        if (save_imgs):
            img = np.round(img * 65535.0).astype(np.uint16)
            assert(cv2.imwrite(
                radiance_dir + img_name,
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            )), f"failed to save to {radiance_dir + img_name}"
    