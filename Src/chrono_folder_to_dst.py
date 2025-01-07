#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
For any OS operations or others

@author: bohsun
"""

import os
import shutil

def move_and_rename_files(src_folder, dst_folder, file_name_ext):
    
    # Iterate through each sub-folder in the source folder
    for sub_folder in os.listdir(src_folder):
        sub_folder_path = os.path.join(src_folder, sub_folder)
        
        # Check if the path is a directory
        if os.path.isdir(sub_folder_path):
            # Get all frame files in the sub-folder
            frame_files = [f for f in os.listdir(sub_folder_path) if f.startswith("frame_") and f.endswith(file_name_ext)]
            
            # Sort the frame files based on the frame number
            frame_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
            
            # Find the last second frame file
            if len(frame_files) >= 2:
                second_last_frame_file = frame_files[-2]
                new_file_name = sub_folder + file_name_ext
                
                # Define source and destination paths for the file
                src_file_path = os.path.join(sub_folder_path, second_last_frame_file)
                dst_file_path = os.path.join(dst_folder, new_file_name)
                
                # Copy and rename the file to the destination folder
                shutil.copy2(src_file_path, dst_file_path)
                # print(f"Copied and renamed: {src_file_path} to {dst_file_path}")
            
            else:
                print(f"Not enough frame files in {sub_folder_path} to perform the operation.")
                
# Example usage:
src_folder = "/home/bohsun/UW_Madison/Research/build_chrono_internal/bin/SENSOR_OUTPUT/LunarGbuffers/DepthMap/"
dst_folder = "/home/bohsun/UW_Madison/Research/SynthDataset_Default/DisparityMapLeft/BIN/"
file_name_ext = ".bin"
move_and_rename_files(src_folder, dst_folder, file_name_ext)
