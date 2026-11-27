#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Get output of the calibrated physics-based camera

@author: Bo-Hsun Chen
"""
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np
import glob
import rawpy
import cv2
import matplotlib.pyplot as plt
import scipy
import importlib.util
import sys
import torch
from math import pi
import json
import argparse
from utils import CropFourCornersLayout

#############################
#### Function set starts ####
#############################

## Read images from bin files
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

############################
######## Parameters ########
############################

#### Parse arguments ####
parser = argparse.ArgumentParser(description='get_calibtated_cam_output')
parser.add_argument(
    '--cond', required=True, type=str, default="",
    choices=["expsr_cali", "SimScene01", "SimScene02", "SimScene03", "SimExperiment", "SimRealScene01"],
    help="which condition to run: expsr_cali, SimScene01, SimScene02, SimScene03, SimExperiment, SimRealScene01"
)
parser.add_argument(
    '--defocus_type', required=True, type=str, default="",
    choices=["gaussian", "uniform"],
    help="which defocus type to run: gaussian or uniform"
)

args = parser.parse_args()
cond = args.cond
defocus_type = args.defocus_type

# cond = "SimRealScene01"
# defocus_type = "gaussian"

#### Paths ####
phys_cam_model_path = "../../DiffPhysCam-NovelViewSynthesis/models/cam_model.py"
phys_cam_model_params_path = f"../phys_cam_model_params_defocus_{defocus_type}.json"

# focus_dists = [150, 300, 600, 1000, 1500, 2000] # [mm]
# depths = [150, 300, 600, 1000, 1500, 2000] # [mm]

device ="cuda"
fig_dpi = 120
# shrink_factor = 1

noise_amp = 0.40
near_clip = 0.005 # [m]



# cond = "expsr_cali"
# cond = "defocus_cali"
# cond = "SimScene01"
# cond = "SimScene02"
# cond = "SimScene03"
# cond = "sim_experiment"

if (cond in ["expsr_cali", "defocus_cali"]):
    
    radiance_dir           = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Synth/EXPSR_PNG/"
    expsr_cam_configs_path = "../../DiffPhysCam_Data/CameraCalibrateExp_Data/Synth/EXPSR_PNG/expsr_calibrate_table.json"
    dst_img_dir            = "../../DiffPhysCam_Data/CameraCalibrateExp_Output/EXPSR_OUTPUT_PNG/"
    
    img_h = 1536
    img_w = 2048
    depth_map_h = 1536 // 2
    depth_map_w = 2048 // 2

    box_inside_len = 1.0 # [m]
    scene_center = np.array([box_inside_len / 2, 0., box_inside_len / 2])
    nominal_light_center_posi = np.array([0.250, 0.275, box_inside_len])
    max_scene_light = 1800 * 0.10 / np.sum((scene_center - nominal_light_center_posi)**2) # [lux = lumen/m^2]


elif (cond in ["SimScene01", "SimScene02", "SimScene03"]):
    
    img_h = 768
    img_w = 1024
    depth_map_h = 768
    depth_map_w = 1024

    max_scene_light = 400
    
    radiance_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/radiances_wo_ground/"
    src_defocus_tensor_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/defocus_matrices_gaussian_wo_ground/"
    src_depth_map_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/depth_maps_wo_ground/"
    # cam_trnsfrm_table_path = "../../DiffPhysCam-NovelViewSynthesis/Src/sim_cam_trnsfrm_table.json"
    # dst_trnsfrms_and_configs_dir = "/../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/"
    # dst_img_dir = "../Data/Synth/Debug/"
    dst_img_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/imgs_wo_ground/"
    
    
    ## procedure options
    generate_img = 1

    ## saving switches
    save_imgs = 1
    save_defocus_tensor = 0
    save_configs_json = 0
    
    viz = 0
    
    far_clip = 100 # [m]

elif (cond in ["SimRealScene01"]):
    
    img_h = 768
    img_w = 1024
    depth_map_h = 768
    depth_map_w = 1024

    # max_scene_light = 1470 * 0.6 * 0.866758
    # max_scene_light = 1470 * 0.6 * (0.8264549905061721 * 0.9284522051215172 * 0.9739611183404923) # Full camera
    max_scene_light = 1470 * 0.6 *   (0.8286105754375458 * 0.9289615582227707 * 0.9741528499126434) # NoDefocus camera
    
    radiance_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/radiances_wo_ground/"
    
    # cam_config_table_path = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond[3:]}/trnsfrms_and_configs_train_wo_ground.json"
    cam_config_table_path = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond[3:]}/trnsfrms_and_configs_test_wo_ground.json"
    
    src_defocus_tensor_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond[3:]}/defocus_matrices_gaussian_wo_ground/"
    
    # dst_img_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/train_imgs_wo_ground_Full/"
    # dst_img_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/test_imgs_wo_ground_Full/"
    # dst_img_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/train_imgs_wo_ground_NoDefocus/"
    dst_img_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/test_imgs_wo_ground_NoDefocus/"
    
    bgd_color = np.array([85 / 255.0, 85 / 255.0, 85 / 255.0], dtype=np.float32)
    bgd_color_tol = 2 / 255.0
    
    viz = 0
    save_imgs = 1
    
    far_clip = 100 # [m]


elif (cond in ["SimExperiment"]):
    
    img_h = 768
    img_w = 1024
    depth_map_h = 768
    depth_map_w = 1024

    max_scene_light = 1470 * 0.6 * 0.866758
    
    src_radiance_dir      = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/radiances/"
    src_depth_dir         = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/depth_maps/"
    dst_img_dir           = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/imgs/"
    dst_defocus_D_map_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{cond}/defocus_maps/"
    # src_radiance_dir = "/home/bohsun/Downloads/SimExperiment/Radiance/"
    # src_depth_dir = "/home/bohsun/Downloads/SimExperiment/Depth/"
    # dst_img_dir = "/home/bohsun/Downloads/SimExperiment/imgs/"
    # dst_defocus_D_map_dir = "/home/bohsun/Downloads/SimExperiment/defocus_maps/"
    
    ## saving switches
    save_imgs = 1
    save_defocus_D_map = 1
    add_annotate = 1
    
    viz_img = 0
    viz_defocus_map = 0
    
    ## font style
    font_scale = 1
    font_color = (0.0, 0.0, 0.0) # (B, G, R)
    font_thickness = 2
    font_style = cv2.FONT_HERSHEY_SIMPLEX
    txt_posi_x = 10
    txt_posi_y0 = 30
    txt_posi_dy = 35
    
    far_clip = 1e5 # [m]



######################
######## MAIN ########
######################

#### Import phys_cam model from DiffPhysCam-NovelViewSynthesis repo ####
spec = importlib.util.spec_from_file_location("phys_cam", phys_cam_model_path)
my_modules = importlib.util.module_from_spec(spec)
sys.modules["module.name"] = my_modules
spec.loader.exec_module(my_modules)

phys_cam = my_modules.PhysDiffCamera(img_h, img_w, 1234, 'cuda')
with open(phys_cam_model_params_path) as json_file:
    cam_params = json.load(json_file)

pixel_size = cam_params["pixel_size"] # [m]
rgb_QEs = np.array(cam_params["rgb_QEs"], dtype=float)
gain_params = cam_params["gain_params"]
noise_params = cam_params["noise_params"]
noise_params["noise_gains"] = noise_amp * np.array(noise_params["noise_gains"], dtype=float)
noise_params["STD_reads"] = noise_amp * np.array(noise_params["STD_reads"], dtype=float)

if (cond in ["SimRealScene01", "SimExperiment"]):
    focal_length = 0.00572951691782118 # [m]
    hFOV = 1.1278099154119037 # [rad]
    
    # rgb_QEs[0] *= 0.993019
    # rgb_QEs[1] *= 0.910688
    # rgb_QEs[2] *= 0.857432

else:
    ## lens parameters (Arducam LN042 5mm lens)
    focal_length = cam_params["focal_length"] # [m]
    hFOV = cam_params["hFOV"] * pi / 180.0 # [rad]

sensor_width = 2 * focal_length * np.tan(hFOV / 2) # [m]



phys_cam.BuildVignetMask(sensor_width, focal_length) 
phys_cam.artifact_switches = {
    "vignetting":   True,
    "defocus_blur": True,
    "aggregate":    True,
    "add_noise":    False if (cond in ["SimRealScene01"]) else True,
    "expsr2dv":     True,
}

phys_cam.SetModelParameters(sensor_width, pixel_size, max_scene_light, rgb_QEs, gain_params, noise_params)

if (cond == "expsr_cali"):

    with open(expsr_cam_configs_path) as json_file:
        cam_configs_dict = json.load(json_file)

    radiance_name = "radiance_expsr_distorted.png"
    depth_map_name = "depth_expsr_distorted.bin"
    
    ## read synthetic radiance and depth map
    radiance = cv2.imread(radiance_dir + radiance_name, cv2.IMREAD_UNCHANGED)
    assert (radiance is not None), f"Failed to read {radiance_dir + radiance_name}"
    radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
    radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
    if (img_h < radiance.shape[0]):
        radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    
    depth_map = ReadDepthFromFile(radiance_dir + depth_map_name) # [m]
    
    depth_map[depth_map < near_clip] = 0.
    # depth_map[depth_map > far_clip] = 0.
    if (depth_map.shape[0] > depth_map_h):
        depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
    
    
    num_cam_configs = cam_configs_dict["length"]
    for cam_config_idx in range(num_cam_configs):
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
        
        
        cam_config["ISO"] = np.power(10, (int(ISO_dB_str) / 20.0)) * 100.0 # [%]
        
        # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
        cam_ctrl_params = [
            cam_config["aperture_num"], cam_config["expsr_time"],
            cam_config["ISO"], cam_config["focal_length"],
            cam_config["focus_dist"]
        ]
        
        sparse_tensor, defocus_D_map = phys_cam.GetSparseTensor(
            depth_map,
            cam_config,
            defocus_type,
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
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        print(f"Saving image [{cam_config_idx + 1} / {num_cam_configs}]")
        assert(cv2.imwrite(
            dst_img_dir + img_name,
            img,
        )), f"Failed to save to {dst_img_dir + img_name}"

        # [left, right, top, bottom]
        crop1 = [ 381,  810,  204,  538]
        crop2 = [1240, 1668,  204,  538]
        crop3 = [ 381,  809, 1063, 1395]
        crop4 = [1238, 1666, 1063, 1395]
        pad = 10 # [px]
        segment = 10 # [px]
        
        crop_img = CropFourCornersLayout(img, crop1, crop2, crop3, crop4, pad, segment, fill_value=np.iinfo(img.dtype).max)

        assert(cv2.imwrite(
            dst_img_dir + "Cropped/crop_" + img_name,
            crop_img,
        )), "Failed to save to dst_img_dir + 'Cropped/crop_' + img_name"


elif (cond in ["SimScene01", "SimScene02", "SimScene03"]):
    
    # radius = 2.65 * 1.414 # [m]
    radius = 0.88 * 1.414 # [m]
    
    if (cond in ["SimScene01", "SimScene03"]):
        sun_azis = ["000", "090", "180"] # [deg]
        sun_polar = "045" # [deg]
    
    elif (cond in ["SimScene02"]):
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
    #### Build cam transform dict
    # with open(cam_trnsfrm_table_path) as json_file:
    #     cam_trnsfrm_table = json.load(json_file)
    
    # cam_trnsfrm_dict = {}
    # for key, value in cam_trnsfrm_table.items():
    #     if (not isinstance(value, int)):
    #         cam_trnsfrm_dict[value["name"]] = value["trnsfrm"]
        
    # del cam_trnsfrm_table
    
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
            
            depth_map_name = f"depth_polar_{polar_str}_azi_{azi_str}.exr"
            if (generate_img):
                depth_map = cv2.imread(os.path.join(src_depth_map_dir, depth_map_name), cv2.IMREAD_UNCHANGED)
                if depth_map is None:
                    print(f"Skipped reading {os.path.join(src_depth_map_dir, depth_map_name)}")
                    continue

                depth_map[depth_map < near_clip] = 0.
                depth_map[depth_map > far_clip] = 0.
                depth_map = depth_map / 1
                if (depth_map_h < depth_map.shape[0]):
                    depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
                
            
            for focus_dist_key, focus_dist_value in focus_dist_dicts[polar_idx].items():
                defocus_mtrx_name = f"polar_{polar_str}_azi_{azi_str}_U_{focus_dist_key}.npz"
                if (generate_img):
                    # defocus_tensor, defocus_D_map = phys_cam.GetSparseTensor(
                    #     depth_map,
                    #     {
                    #         "focal_length": focal_length,
                    #         # "focus_dist": focus_dist_value,
                    #         "focus_dist": focus_dist_value/1,
                    #         "aperture_num": aperture_nums[polar_idx]
                    #     },
                    # )
                    # if (save_defocus_tensor):
                    #     np.savez_compressed(
                    #         os.path.join(dst_defocus_tensor_dir, defocus_tensor_name),
                    #         indices=defocus_tensor.indices().numpy(),
                    #         values=defocus_tensor.values().numpy(),
                    #         shape=defocus_tensor.shape,
                    #     )
                    # pass

                    defocus_tensor_path = os.path.join(src_defocus_tensor_dir, defocus_mtrx_name)
                    try:
                        loaded_data = np.load(defocus_tensor_path)

                    except FileNotFoundError:
                        # defocus_mtrxs = None
                        # break
                        assert False, f"defocus tensor not found: {defocus_tensor_path}"

                    # print(f"takes {np.round(time.time() - t_start, 4)} sec to load a parse_tensor dict")
                    defocus_mtrx = torch.sparse_coo_tensor(
                        torch.tensor(loaded_data['indices']),
                        torch.tensor(loaded_data['values']),
                        tuple(loaded_data['shape']),
                    )

                pass

                for sun_azi in sun_azis:
                # for sun_azi in ["000"]: # debug
                    
                    ## Read synthetic radiance and depth map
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
                                [defocus_mtrx.to(device)],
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
                            
                        # trnsfrms_and_configs_all.append({
                        #     "img_name": img_name,
                        #     "trnsfrm": cam_trnsfrm_dict[f"polar_{polar_str}_azi_{azi_str}"],
                        #     "cam_ctrl_params": cam_ctrl_params,
                        #     "defocus_mtrx_name": defocus_tensor_name[:-4],
                        #     "envmap_name": f"envmap_{sun_azi}_{sun_polar}_nvDiffRec",
                        # })
                        
                        ## Save output image
                        if (generate_img and save_imgs):
                            img = np.round(img * 65535.0).astype(np.uint16)
                            assert(cv2.imwrite(
                                os.path.join(dst_img_dir, img_name),
                                cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA),
                            )), f"failed to save to {dst_img_dir + img_name}"
                        pass
                        
                        ## Print log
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
    
    if (save_configs_json):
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
            
            with open(dst_json_path, "w") as outfile: 
                json.dump(trnsfrms_and_configs_json, outfile, indent=4)
            
        pass

elif (cond in ["SimRealScene01"]):
        
    #### Build cam transform dict
    with open(cam_config_table_path) as json_file:
        cam_trnsfrm_table = json.load(json_file)
    
    cam_trnsfrm_dict = {}
    cam_trnsfrm_dict = cam_trnsfrm_table["frames"]
        
    del cam_trnsfrm_table
    
    img_idx = 0
    for img_idx_str in cam_trnsfrm_dict:
    # for img_idx_str in ["100"]: # debug
        cam_config = cam_trnsfrm_dict[img_idx_str]
        
        #### Read radiance
        radiance_name = cam_config["img_name"][:-11] + ".png"
        radiance = cv2.imread(radiance_dir + radiance_name, cv2.IMREAD_UNCHANGED)
        assert(radiance is not None), f"failed to read {radiance_dir + radiance_name}"
        
        radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGBA)
        radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
        if (img_h < radiance.shape[0]):
            radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            
        ## Remove over-exposed pixels
        # radiance[:, :, 3][cv2.cvtColor(radiance, cv2.COLOR_RGBA2GRAY) > 0.99] = 0.
        
        ## Remove background
        bgd_mask = np.all(
            (bgd_color - bgd_color_tol < radiance[:, :, 0:3]) & (radiance[:, :, 0:3] < bgd_color + bgd_color_tol),
            axis=2
        )
        radiance[:, :, 3][bgd_mask] = 0.
        
        ## Zero RGB where alpha is zero
        radiance[:, :, 0:3][radiance[:, :, 3] < 1e-6] = 0.
        mask = np.copy(radiance[:, :, 3])
        radiance = cv2.cvtColor(radiance, cv2.COLOR_RGBA2RGB)
        
        #### Read defocus matrix
        defocus_mtrx_name = cam_config["defocus_mtrx_name"] + ".npz"
        
        defocus_tensor_path = os.path.join(src_defocus_tensor_dir, defocus_mtrx_name)
        try:
            loaded_data = np.load(defocus_tensor_path)

        except FileNotFoundError:
            assert False, f"defocus tensor not found: {defocus_tensor_path}"

        defocus_mtrx = torch.sparse_coo_tensor(
            torch.tensor(loaded_data['indices']),
            torch.tensor(loaded_data['values']),
            tuple(loaded_data['shape']),
        )
    
        # cam_ctrl_params: [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
        
        img = phys_cam(
            torch.tensor(radiance).unsqueeze(0).to(device),
            [defocus_mtrx.to(device)],
            torch.tensor([cam_config["cam_ctrl_params"]], dtype=torch.float32),
            depth_map_h, depth_map_w,
        )[0].detach().cpu().numpy()

        img = np.concatenate((img, np.ones((img.shape[0], img.shape[1], 1), dtype=float)), axis=2)
        img[mask < 1e-6, 0:4] = 0
        
        if (viz):
            plt.figure(dpi=fig_dpi)
            plt.imshow(img)
            plt.show()
        pass
            
        img_name = cam_config["img_name"]
            
        if (save_imgs):
            img = np.round(img * 65535.0).astype(np.uint16)
            assert(cv2.imwrite(
                os.path.join(dst_img_dir, img_name),
                cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA),
            )), f"failed to save to {dst_img_dir + img_name}"
        pass
        
        ## Print log
        if ((img_idx + 1) % 10 == 0 or img_idx == 0):
            print(f"g.t. Img [{img_idx+1}/{len(cam_trnsfrm_dict)}] created")
        
        img_idx += 1
    
    
elif (cond == "SimExperiment"):

    radiance_paths = glob.glob(os.path.join(src_radiance_dir, "*.png"))
    assert (len(radiance_paths) > 0), f"Not find any images in {os.path.join(src_radiance_dir, '*.png')}"
    radiance_paths.sort(key=lambda x: int(x.split('_')[-1][:-4]))
    
    num_imgs = len(radiance_paths) + 90 * 2
    out_img_idx = 0
    changed_max_scene_light = False
    for radiance_path_idx in range(len(radiance_paths)):
    # for radiance_path_idx in range(361, 391): # debug
    # for radiance_path_idx in [185]: # debug
        if ((changed_max_scene_light == False) and (radiance_path_idx >= 360)):
            phys_cam.SetModelParameters(sensor_width, pixel_size, 0.4 * max_scene_light, rgb_QEs, gain_params, noise_params)
            changed_max_scene_light = True
    
        radiance_path = radiance_paths[radiance_path_idx]
        img_name = radiance_path.split(os.sep)[-1]
        img_idx = int(img_name.split('_')[-1][:-4])
        
        ## read synthetic radiance and depth map
        radiance = cv2.imread(os.path.join(src_radiance_dir, img_name), cv2.IMREAD_UNCHANGED)
        assert (radiance is not None), f"failed to read {os.path.join(src_radiance_dir, img_name)}"
        radiance = cv2.cvtColor(radiance, cv2.COLOR_BGRA2RGB)
        radiance = radiance.astype(np.float32) / np.iinfo(radiance.dtype).max
        if (radiance.shape[0] > img_h):
            radiance = cv2.resize(radiance, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        
        # depth_map = ReadDepthFromFile(src_depth_dir + img_name[:-4] + ".bin") # [m]
        depth_map = cv2.imread(os.path.join(src_depth_dir, img_name[:-4] + ".exr"), cv2.IMREAD_UNCHANGED) # [m]
        assert (depth_map is not None), f"failed to read {os.path.join(src_depth_dir, img_name[:-4] + '.exr')}"
        depth_map = cv2.flip(depth_map, 0)
        
        depth_map[depth_map < near_clip] = 0.
        depth_map[depth_map > far_clip] = 0.
        depth_map /= 24.0
        if (depth_map_h < depth_map.shape[0]):
            depth_map = cv2.resize(depth_map, (depth_map_w, depth_map_h), interpolation=cv2.INTER_NEAREST)
        
        #### Script of camera control parameter policy ####
        # at Frame 185, focus_dist: 0.5 m to 2.0 m, taking 45 frames
        # at Frame 185, focus_dist: 2.0 m to 0.5 m, taking 45 frames
        # at Frame 500, focus_dist: 0.3 m to 1.8 m, taking 45 frames
        # at Frame 500, focus_dist: 1.8 m to 0.3 m, taking 45 frames
        if   (  0 <= img_idx <=  90): # Frames   0 -  90: (2.828, 0.256, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 0.256, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        
        ## low expsr_time
        elif ( 91 <= img_idx <= 135): # Frames  91 - 135: (2.828, 0.064, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 0.064, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (136 <= img_idx <= 180): # Frames 136 - 180: (2.828, 0.128, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 0.128, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        
        ## play with focus distance
        elif (181 <= img_idx <= 270 and img_idx != 185): # Frames 181 - 270: (1.6, 0.064, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 1.600, "expsr_time": 0.064, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (185 == img_idx): # Frame 185: pause and play with focus distance, (1.6, 0.064, 100.0, 0.005, ???)
            start = 0.5 # [m]
            cam_configs = {"aperture_num": 1.600, "expsr_time": 0.064, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [start]}
            num_sub_frames = 90
            reverse = 1
            end = 2.0 # [m]
            increase_step = (end - start) / (num_sub_frames//2)
            for sub_frame_idx in range(1, num_sub_frames + 1):
                cam_configs["focus_dists"].append(cam_configs["focus_dists"][-1] + increase_step * reverse)
                
                if (sub_frame_idx >= 45):
                    reverse = -1
        
        ## high aperture_num
        elif (271 <= img_idx <= 315): # Frames 271 - 315: (5.656, 0.256, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 5.656, "expsr_time": 0.256, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (316 <= img_idx <= 360): # Frames 316 - 360: (4.000, 0.256, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 4.000, "expsr_time": 0.256, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        
        ## high expsr_time
        elif (361 <= img_idx <= 390): # Frames 361 - 390: (2.828, 0.512, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 0.256, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (391 <= img_idx <= 420): # Frames 391 - 420: (2.828, 1.024, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 1.024, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (421 <= img_idx <= 450): # Frames 421 - 450: (2.828, 2.048, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 2.048, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        
        ## low aperture_num, play with focus distance again
        elif (451 <= img_idx <= 495): # Frames 451 - 495: (2.0, 0.512, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.000, "expsr_time": 0.512, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (496 <= img_idx <= 540 and img_idx != 500): # Frames 496 - 540: (1.6, 0.512, 100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 1.600, "expsr_time": 0.512, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (500 == img_idx): # Frame 500: pause and play with focus distance, (1.6, 0.512, 100.0, 0.005, ???)
            start = 0.3 # [m]
            cam_configs = {"aperture_num": 1.600, "expsr_time": 0.512, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [start]}
            num_sub_frames = 90
            reverse = 1
            end = 1.8 # [m]
            increase_step = (end - start) / (num_sub_frames//2)
            for sub_frame_idx in range(1, num_sub_frames + 1):
                cam_configs["focus_dists"].append(cam_configs["focus_dists"][-1] + increase_step * reverse)
                
                if (sub_frame_idx >= 45):
                    reverse = -1
        
        ## high ISO
        elif (541 <= img_idx <= 585): # Frames 541 - 585: (2.828, 0.256,  800.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 0.256, "ISO": 800.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (586 <= img_idx <= 630): # Frames 586 - 630: (2.828, 0.256, 1600.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 0.256, "ISO": 1600.0, "focal_length": 0.005, "focus_dists": [1.0]}
        
        ## very high ISO to show noise
        elif (631 <= img_idx <= 675): # Frames 631 - 675: (2.828, 0.256, 3200.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 0.256, "ISO": 3200.0, "focal_length": 0.005, "focus_dists": [1.0]}
        elif (676 <= img_idx <= 720): # Frames 676 - 720: (2.828, 2.048,  100.0, 0.005, 1.0)
            cam_configs = {"aperture_num": 2.828, "expsr_time": 2.048, "ISO":  100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        
        # cam_configs = {"aperture_num": 2.828, "expsr_time": 2.048, "ISO": 100.0, "focal_length": 0.005, "focus_dists": [1.0]}
        # ISO_dB_str = "39"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.008, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 1.024, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.256, "focal_length": 0.005, "focus_dist": 1.000}
        # ISO_dB_str = "00"
        # cam_config = {"aperture_num": 4.0, "expsr_time": 0.128, "focal_length": 0.005, "focus_dist": 1.000}
            
        # [aperture_num [1/1], exposure time [sec], ISO [%], focal length [m], focus distance [m]]
        
        for focus_dist in cam_configs["focus_dists"]:
            
            cam_config = cam_configs.copy()
            del cam_config["focus_dists"]
            cam_config["focus_dist"] = focus_dist
            
            cam_ctrl_params = []
            for key in ["aperture_num", "expsr_time", "ISO", "focal_length", "focus_dist"]:
                cam_ctrl_params.append(cam_config[key])
            
            defocus_tensor, defocus_D_map = phys_cam.GetSparseTensor(depth_map, cam_config, kernel_type=defocus_type,)
            # defocus_D_map = defocus_D_map.astype(float) / gain_params["max_CoC"]
            # defocus_D_map = cv2.resize(defocus_D_map, (img_w, img_h), cv2.INTER_LINEAR)
            
            img = phys_cam(
                torch.tensor(radiance).unsqueeze(0).to(device),
                [defocus_tensor.to(device)],
                torch.tensor([cam_ctrl_params], dtype=torch.float32),
                depth_map_h, depth_map_w,
            )[0].detach().cpu().numpy()
            # img[depth_map < near_clip, :] = 0.
            
            if (add_annotate):
                txts = [
                    "100 % lighting" if (img_idx <= 360) else " 25 % lighting",
                    f"aperture num: {cam_config['aperture_num']:.2f}",
                    f"expsr time: {int(1000 * cam_config['expsr_time'])} ms",
                    f"ISO: {int(cam_config['ISO'])} %",
                    f"focus dist: {cam_config['focus_dist']:.3f} m",
                ]
                for txt_idx in range(len(txts)):
                    txt_posi_y = txt_posi_y0 + txt_idx * txt_posi_dy
                    cv2.putText(
                        img, txts[txt_idx],
                        (txt_posi_x, txt_posi_y),
                        font_style, font_scale, font_color, font_thickness, cv2.LINE_AA
                    )
            
            if (viz_img):
                plt.figure(dpi=fig_dpi)
                plt.imshow(img)
                plt.tight_layout()
                plt.axis("off")
                plt.show()
            
            if (viz_defocus_map):    
                plt.figure(dpi=fig_dpi)
                plt.imshow(defocus_D_map, cmap='plasma')
                plt.tight_layout()
                plt.axis("off")
                plt.colorbar(orientation='horizontal', pad=0.01, shrink=0.70)
                plt.show()
            
            ## Save output image
            if (save_imgs):
                img = np.round(img * 65535.0).astype(np.uint16)
                dst_img_path = os.path.join(dst_img_dir, f"img_frame_{str(out_img_idx)}.png")
                assert(cv2.imwrite(
                    dst_img_path,
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                )), f"failed to save to {dst_img_path}"
            
            if (save_defocus_D_map):
                defocus_D_map = defocus_D_map.astype(float) / gain_params["max_CoC"]
                defocus_D_map_path = os.path.join(dst_defocus_D_map_dir, f"defocus_frame_{str(out_img_idx)}.png")
                assert(cv2.imwrite(
                    defocus_D_map_path,
                    cv2.cvtColor((defocus_D_map * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                )), f"Failed to save {defocus_D_map_path}"
            
            ## Print log
            if ((out_img_idx + 1) % 10 == 0 or out_img_idx == 0):
                print(f"g.t. Img [{out_img_idx+1}/{num_imgs}] created")
            
            out_img_idx += 1
        
        
"""        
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
            radiance_name = "radiance_d_" + str(depth).zfill(4) + "_distort.png"
            depth_map_name = "depth_d_" + str(depth).zfill(4) + "_distort.bin"
            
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
"""        