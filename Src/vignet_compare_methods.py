#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validate vignetting gains G_vignet against the vignetting photos, through the camera model.

No calibration happens here: the values of G_vignet come from vignet_calibrate.py and are passed
in with --G_vignets. Each G is applied with the vignetting layer of cam_model.py (PhysDiffCamera,
only the vignetting switch on), to a uniform input radiance of 1. That gives the predicted
vignetting factor V_G,ij = 1 - G * (1 - cos^4(theta_ij)).

Each photo k is a flat scene of unknown brightness s_k, so the prediction is I_ij = s_k * V_G,ij.
s_k is the only quantity fitted here (least squares, closed form, separately for each G and each
photo); it is the unknown scene brightness, not a vignetting parameter. Every G is scored on the
same pixels of the same raw photos, in digital values (DV / full scale).

Output: per-photo RMSE for each G, the pooled RMSE, and paired comparisons over photos between the
first G and each of the others.

@author: Bo-Hsun Chen
"""

import argparse
import glob
import importlib.util
import json
import os
import sys
from math import pi

import cv2
import numpy as np
import torch
from scipy import stats

#########################
#### Parse arguments ####
#########################
parser = argparse.ArgumentParser(description='validate vignetting gains through the camera model')
parser.add_argument('--G_vignets', type=float, nargs='+', required=True,
                    help='vignetting gains to validate, e.g. --G_vignets 0.935394 0.483918 0')
parser.add_argument('--labels', type=str, nargs='+', default=None,
                    help='one label per G_vignet, e.g. --labels model custom none')
parser.add_argument('--png_dir', type=str, default="../../DiffPhysCam_Data/CameraCalibrateExp_Data/Real/VIGNET_PNG/",
                    help='folder of the vignetting photos')
parser.add_argument('--params', type=str, default="../phys_cam_model_params_defocus_gaussian.json",
                    help='camera model parameters JSON')
parser.add_argument('--cam_model_path', type=str, default="../../DiffPhysCam-NovelViewSynthesis/models/cam_model.py",
                    help='path to cam_model.py (PhysDiffCamera)')
parser.add_argument('--tol', type=float, default=0.04,
                    help='outlier rule: ignore pixels brighter than the center value + tol (same as vignet_calibrate.py)')
parser.add_argument('--subtract_bias', action='store_true',
                    help='subtract the per-channel black level (expsr2dv_biases) from the photos')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
args = parser.parse_args()

G_vignets = args.G_vignets
labels = args.labels if args.labels is not None else [f"G={G:g}" for G in G_vignets]
assert len(labels) == len(G_vignets), "--labels needs one label per G_vignet"

with open(args.params) as json_file:
    cam_params = json.load(json_file)

focal_length = cam_params["focal_length"] # [m]
hFOV = cam_params["hFOV"] * pi / 180.0 # [rad]
sensor_width = 2 * focal_length * np.tan(hFOV / 2) # [m]

b_R, b_G, b_B = cam_params["gain_params"]["expsr2dv_biases"]
bias_BGR = np.array([b_B, b_G, b_R], dtype=np.float32) # OpenCV loads images in BGR order

img_h = 1536
img_w = 2048

#####################################
#### Camera model: vignetting only ####
#####################################
spec = importlib.util.spec_from_file_location("phys_cam", args.cam_model_path)
my_modules = importlib.util.module_from_spec(spec)
sys.modules["phys_cam"] = my_modules
spec.loader.exec_module(my_modules)
phys_cam = my_modules.PhysDiffCamera(img_h, img_w, 1234, args.device)

phys_cam.BuildVignetMask(sensor_width, focal_length)
phys_cam.artifact_switches = {
    "vignetting": True,
    "defocus_blur": False,
    "aggregate": False,
    "add_noise": False,
    "expsr2dv": False,
}

def render_vignet_factor(G):
    """Vignetting factor V_G (gray, flattened) from cam_model.py, for a uniform input radiance of 1."""
    gain_params = dict(cam_params["gain_params"])
    gain_params["vignet_gain"] = G
    phys_cam.SetModelParameters(sensor_width, cam_params["pixel_size"], 1.0, cam_params["rgb_QEs"],
                                gain_params, cam_params["noise_params"])
    radiance = torch.ones((1, img_h, img_w, 3), dtype=torch.float32, device=args.device)
    # [aperture_num, expsr_time, ISO, focal_length, focus_dist]; unused with only the vignetting layer on
    cam_ctrl = torch.tensor([[1.0, 1.0, 1.0, focal_length, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        img = phys_cam(radiance, None, cam_ctrl, -1, -1)[0].cpu().numpy() # (H, W, 3), RGB
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).reshape(-1).astype(float) # same gray weights as the photos

V = {label: render_vignet_factor(G) for label, G in zip(labels, G_vignets)}

#####################
#### Load photos ####
#####################
## center pixel: same as vignet_calibrate.py (smallest ray angle)
x = (np.arange(img_w) - (img_w - 1)/2.0) * (sensor_width / img_w)
y = (np.arange(img_h) - (img_h - 1)/2.0) * (sensor_width / img_w)
cntr_idx = np.argmin(np.sqrt(x**2 + y[:, np.newaxis]**2).reshape(-1))

png_paths = sorted(glob.glob(os.path.join(args.png_dir, "*.png")))
assert len(png_paths) >= 2, f"need at least 2 photos in {args.png_dir}"
K = len(png_paths)

rmse = {label: np.zeros(K) for label in labels}
s_fit = {label: np.zeros(K) for label in labels}
sse_tot = {label: 0.0 for label in labels}
n_tot = 0
I_cs = np.zeros(K)

for k, png_path in enumerate(png_paths):
    img = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
    full_scale = np.iinfo(img.dtype).max
    if args.subtract_bias:
        img = cv2.cvtColor(img.astype(np.float32) / full_scale - bias_BGR, cv2.COLOR_BGR2GRAY)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / full_scale
    img = img.reshape(-1).astype(float)

    I_cs[k] = img[cntr_idx]
    valid = ~(img > I_cs[k] + args.tol) # outlier rule, same pixels for every G
    I = img[valid]
    n_tot += valid.sum()

    for label in labels:
        m = V[label][valid]
        s = np.dot(I, m) / np.dot(m, m) # unvignetted brightness of photo k
        sse = np.sum((I - s * m) ** 2)
        s_fit[label][k] = s
        rmse[label][k] = np.sqrt(sse / valid.sum())
        sse_tot[label] += sse

################
#### Report ####
################
print(f"photos: {K}, subtract_bias: {args.subtract_bias}, tol: {args.tol}, device: {args.device}")
print(f"cam_model: {os.path.abspath(args.cam_model_path)}")
print(f"center value I_c per photo: min {I_cs.min():.4f}, median {np.median(I_cs):.4f}, max {I_cs.max():.4f}")
print()
print("Per-photo RMSE of I = s_k * V_G [DV / full scale]")
print(f"{'photo':<20}{'I_c':>8}" + "".join(f"{label:>14}" for label in labels))
for k in range(K):
    print(f"{os.path.basename(png_paths[k]):<20}{I_cs[k]:>8.4f}" + "".join(f"{rmse[label][k]:>14.6f}" for label in labels))
print()
print(f"{'':<20}{'G_vignet':>10}{'pooled RMSE':>14}{'mean RMSE':>12}{'corner V_G':>12}")
corner_idx = 0 # pixel (0, 0): largest ray angle
for label, G in zip(labels, G_vignets):
    print(f"{label:<20}{G:>10.6f}{np.sqrt(sse_tot[label] / n_tot):>14.6f}{rmse[label].mean():>12.6f}{V[label][corner_idx]:>12.4f}")
print()

ref = labels[0]
print(f"Paired over photos, RMSE({ref}) - RMSE(other); < 0 means {ref} fits better")
for label in labels[1:]:
    d = rmse[ref] - rmse[label]
    half = stats.t.ppf(0.975, K - 1) * d.std(ddof=1) / np.sqrt(K)
    print(f"  vs {label:<16} mean {d.mean():.6f}, 95% CI [{d.mean() - half:.6f}, {d.mean() + half:.6f}] (t, df = {K - 1}), "
          f"{ref} better on {np.sum(d < 0)} of {K} photos")
