#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate folders and a config JSON table based on the file names in the input folder

(mainly batchly store the output frames from Chrono::Sensor)

@author: Bo-Hsun Chen
"""
import os
import json
import numpy as np

#### arguments ####
input_dir = "/home/bohsun/UW_Madison/Research/CameraCalibrateExp/Data/Real/EXPSR_PNG/"
output_dir = "/home/bohsun/UW_Madison/Research/build_chrono_internal/bin/PHYS_CAM_CALIBRATE/phys_cam/BIN/"
json_dst_dir = "/home/bohsun/UW_Madison/Research/build_chrono_internal/data/robot/curiosity/rocks/"
json_table_name = "expsr_calibrate_table.json"

'''
format:
{
    "0":{
        "N": 40,
        "ISO": 3
        "expsr_time": 256, 
    },
    ...
    ...
    "length": 216
}
'''

param_dict = dict()
# Ensure output folder exists
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

file_names = os.listdir(input_dir)
file_names.sort()

## Iterate through all files in the input folder
for filename_idx in range(len(file_names)):
# for filename_idx in [23]: # test
    filename = file_names[filename_idx]
    if os.path.isfile(os.path.join(input_dir, filename)):
        
        # Get the name without the extension
        # folder_name = os.path.splitext(filename)[0]
        
        # Create a corresponding folder in the output folder
        # new_folder_path = os.path.join(output_dir, folder_name)
        # os.makedirs(new_folder_path, exist_ok=True)
        
        aprtr_num, ISO, expsr_time = filename[:-4].split('_')[1::2]
        aprtr_num, ISO, expsr_time = np.round(int(aprtr_num) / 10.0, 1), int(ISO), int(expsr_time)
        param_dict[filename_idx] = {"N": aprtr_num,
                                    "ISO": ISO,
                                    "expsr_time": expsr_time,
                                   }

param_dict["length"] = len(file_names)

with open(json_dst_dir + json_table_name, "w") as outfile:
    json.dump(param_dict, outfile, indent=4)
        
