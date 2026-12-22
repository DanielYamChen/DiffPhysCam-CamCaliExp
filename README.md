# DiffPhysCam-CamCaliExp
This is one of the official repositories of the following paper:

📄 [**DiffPhysCam: Differentiable Physics-Based Camera Simulation for Inverse Rendering and Embodied AI**](https://arxiv.org/abs/2508.08831) (arXiv preprint)

The other GitHub repository for this paper is here: [DiffPhysCam-NovelViewSynthesis](https://github.com/DanielYamChen/DiffPhysCam-NovelViewSynthesis)

---
## 📌 Scope

This repository aims to reproduces the results in *Sec. III-B: Calibration methods* and *Sec. V: SIMULATION OF AGV IN VIRTUAL ENVIRONMENT* in the paper.

## 🗃️ Dataset

Please download the folder named `DiffPhysCam_Data` of the dataset and the output results from [HuggingFace](https://huggingface.co/datasets/DanielYamChen/DiffPhysCam_Data) (we will also have a backup in Zenodo) and arrange the folder structure on your machine as follows:
```
├─ DiffPhysCam-CamCaliExp/
│  └─ Src/
│  └─ ...
│
├─ DiffPhysCam-NovelViewSynthesis/
│  ├─ Src/
│  ├─ train.py
│  └─ test.py
│  └─ ...
│
└─ DiffPhysCam_Data/
   ├─ CameraCalibrateExp_Data/
   ├─ CameraCalibrateExp_Output/
   ├─ NovelViewSynthesis_Data/
   └─ NovelViewSynthesis_Output/
```

---

## 📦 Required Packages

Firstly, you need to clone the other repo of this paper ([DiffPhysCam-NovelViewSynthesis](https://github.com/DanielYamChen/DiffPhysCam-NovelViewSynthesis)) as shown above, which contains the camera model structure defined in PyTorch.

This project was tested using Anaconda3. Crucial packages and their versions to install are listed below.

* A system-wide CUDA 12.3 installed in `/usr/local/cuda-12.3`
* Python 3.10
* pytorch 2.10.0 (compiled with CUDA 12.8)
* **nvdiffrast** 0.4.0
* **tinycudann** 2.0
* **numba** 0.64.0 (Notice: this is NOT `numba-cuda` from NVIDIA)

Please refer the GitHub repo of [NVDiffRecMC](https://github.com/nvlabs/nvdiffrecmc) to see how to install the packages above.

The package list printed by `conda list` is also provided in [anaconda_list.txt](anaconda_list.txt) for reference.

---

## ▶️ Run for Sec. III-B Calibration methods

Go to `Src/` folder, and run the commands below in a command line interface (CLI) to reproduce results in the paper. The following steps allow one to build the `phys_cam_model_params_defocus_{gaussian,uniform}.json`, which defines the camera model parameters, from scratch.

Figure, table, and appendix numbers below refer to the revised paper.

| Paper item | Command (in `Src/`) |
|---|---|
| Fig. 5(b), $G_{vignet}$, $R^2$, RMSE (Sec. III-B) | `python vignet_calibrate.py --viz_result` |
| Fig. 23 and the earlier $G_{vignet}$ used in all experiments (Appendix B) | `python vignet_calibrate.py --method custom --viz_result` |
| Fig. 7, Table I | `python defocus_blur_calibrate.py --kernel_type {gaussian, uniform} --viz_steps` |
| Fig. 9 | `python expsr_sim2real_calibrate.py` |
| Fig. 10 | `python noise_calibrate_precise.py --viz_result` |
| Figs. 12 and 13, Table II | `python motion_blur_calibrate.py --viz_result` |
| Figs. 24 and 25, gamma values in Appendix D (raw digital values) | `python gamma_calibrate.py --expsr_option {expsr_time, ISO} --viz_slope_plots --viz_slope_hists` |
| Appendix D comparison with the bias $b$ subtracted | `python gamma_calibrate.py --expsr_option {expsr_time, ISO} --subtract_bias` |
| Fig. 14 | `python get_calibtated_cam_output.py --cond expsr_cali --defocus_type {gaussian, uniform}` |

### Distortion calibration
```bash
python distort_calibrate.py [--viz_result]
```
* `--viz_result` is an optional flag to draw and display the caught corners and calibration result

### Vignetting calibration
The script runs either the corrected calibration (default, `--method model`) or the earlier, erroneous implementation (`--method custom`), so both results in the paper can be reproduced from the same 20 photos.

```bash
# corrected calibration (Sec. III-B, Fig. 5(b))
python vignet_calibrate.py [--viz_result]

# earlier implementation, whose G_vignet was used in all experiments of the paper (Appendix B, Fig. 23)
python vignet_calibrate.py --method custom [--viz_result]
```
* `--viz_result` is an optional flag to plot the intensity falloff ratios against the ray angles with the fitted line: Fig. 5(b) with the default method, and Fig. 23 with `--method custom`.

* `--method model` (default) follows Eq. 2a: each photo is divided by its center-pixel value, pixels brighter than the center value by more than 0.04 are discarded, the ratios are averaged over the 20 photos, and $G_{vignet}$ is fitted by zero-intercept least squares. `--method custom` reproduces the earlier implementation, which shifted each photo so that its center value became 1.0, fitted a line with an intercept, and kept only the slope. In both methods, $R^2$ (centered) and RMSE are computed from the line that is used, $Y = G_{vignet} \cdot X$.

* The script prints $G_{vignet}$, $R^2$, and RMSE, the range of the center intensity over the 20 photos, by which the earlier implementation scaled the gain, and the corner factor, i.e., the rendered intensity at the image corner relative to its unvignetted value, $1 - G_{vignet} \cdot (1 - \cos^4\theta)$, for both the gain in the JSON file and the newly fitted gain. These correspond to the values in Sec. III-B and Appendix B. The $R^2$ reported in the original submission was that of the line with the intercept, which the current script does not print.

* `--cntr_patch` (side length of a central reference patch) and `--subtract_bias` (subtract the black level before dividing) are optional variants that were not used in the paper.

* **Important:** `vignet_gain` in `gain_params` in `phys_cam_model_params_defocus_{gaussian,uniform}.json` is kept at the earlier value from `--method custom`, because all experiments in the paper (Secs. IV and V) used it. Keep this value to reproduce the paper's results. Replace it with the corrected value only for new experiments.


### Defocus-blur calibration
```bash
python defocus_blur_calibrate.py --kernel_type gaussian [--viz_steps] [--save_output]
python defocus_blur_calibrate.py --kernel_type uniform [--viz_steps] [--save_output]
```
* `--viz_steps` is an optional flag to generate Fig. 7.

* `--save_output` is an optional flag to generate the defocused synthetic images (some examples are shown in Fig. 8), which will be saved in `CameraCalibrateExp_Output/DEFOCUS_GAUSSIAN_OUTPUT_PNG/` and `CameraCalibrateExp_Output/DEFOCUS_UNIFORM_OUTPUT_PNG/` folders.

* The dropping lengths after calibration are reported in Table I in the paper.

* Copy and paste the `defocus_gain` value rounded to the first digit to `defocus_gain` in `gain_params` in `phys_cam_model_params_defocus_gaussian.json` and `phys_cam_model_params_defocus_uniform.json` (Gaussian-defocused value should go to Gaussian-defocused JSON file, and Uniform-defocused value should go to Uniform-defocused JSON file, respectively.)


### Exposure calibration
```bash
python expsr_sim2real_calibrate.py
```
* Generate Fig. 9(a) to (c), and output the calibrated $QE$, $D_{dark}$, and $expsr2dv\_bias$ values in the CLI for the Red, Green, and Blue channels, respectively. And copy and paste the `QEs` values to `rgb_QEs`, the `D_darks` values to `dark_currents` in `noise_params`, and the `expsr2dv_biases` values to `expsr2dv_biases` in `gain_params` in `phys_cam_model_params_defocus_{gaussian,uniform}.json`.


### Noise calibration
```bash
python noise_calibrate_precise.py [--viz_result]
```
* `--viz_result` is an optional flag to generate Fig. 10(a) to (c).

* The script prints the $R^2$ values of the 13 exposure conditions for each channel (Sec. III-B), and the number of data points with negative normalized means, which are described in the caption of Fig. 10.

* Copy and paste the `noise_gains` values to `noise_gains` and the `sigma_reads` values to `STD_reads` in `noise_params` in `phys_cam_model_params_defocus_{gaussian,uniform}.json`.


### Motion-blur calibration
```bash
python motion_blur_calibrate.py [--viz_result]
```
* `--viz_result` is an optional flag to generate Fig. 12.

* Calibrated synthetic results (some examples are shown in Fig. 13) are saved in `CameraCalibrateExp_Data/Synth/MOTION_PNG/Iter1`.

* The transition angles after calibration are reported in Table II in the paper.


### Gamma calibration
The slopes are computed from the raw digital values by default. With `--subtract_bias`, the per-channel bias $b$ of Eq. 8 (`expsr2dv_biases` in `phys_cam_model_params_defocus_gaussian.json`) is subtracted before taking the logarithm, which gives the comparison in Appendix D.

```bash
# raw digital values (the gamma values in Appendix D)
python gamma_calibrate.py --expsr_option expsr_time [--viz_slope_plots] [--viz_slope_hists]
python gamma_calibrate.py --expsr_option ISO [--viz_slope_plots] [--viz_slope_hists]

# bias b subtracted (the comparison in Appendix D)
python gamma_calibrate.py --expsr_option expsr_time --subtract_bias
python gamma_calibrate.py --expsr_option ISO --subtract_bias
```
* `--expsr_option` chooses the control factor for varying exposure: `expsr_time`, `aprtr_num`, or `ISO`. The aperture variations (`aprtr_num`) were excluded from the gamma estimate in the paper because the aperture was adjusted by hand.

* Saturation rule (default): a probe whose raw digital value exceeds 0.95 of the full scale is excluded, together with both line segments that end at it. Gamma is the mean of all remaining slopes, printed with its median, a 95% t-interval, and the number of slopes. The mean $R^2$ is computed from straight-line fits to the unsaturated probes of each curve.

* `--viz_slope_plots` is an optional flag to generate plots of the relationships between RGB digital values and the exposure parameter. Some examples are shown in Fig. 24.

* `--viz_slope_hists` is an optional flag to generate the histograms of slope distributions in Fig. 25. The orange bar collects the slopes above 1.05, and the script prints their counts.

* The values in Appendix D are printed for the red, green, and blue channels: the mean slope (gamma) with its median, 95% t-interval, and number of slopes, and the mean $R^2$ of the curves. Running with `--subtract_bias` prints the same quantities with $b$ subtracted, which shows that the log-log curves become bent; hence the slopes are computed from the raw digital values.

* `--cover_sat_seg` reproduces the slope selection of the original submission (averaging the two most populated histogram bins) and is kept only for reference.


### Final calibrated synthetic image demonstration
```
python get_calibtated_cam_output.py --cond expsr_cali --defocus_type {gaussian, uniform}
```
* Generate and save the final calibrated synthetic images to `CameraCalibrateExp_Output/EXPSR_OUTPUT_PNG/`. The uncropped version of the synthetic images are in the folder, and the `crop` sub-folder contains the cropped version (some examples are shown in Fig. 14).


---

## ▶️ Run for Sec. V: SIMULATION OF AGV IN VIRTUAL ENVIRONMENT
### Step 1: Download and install Project Chrono
* Firstly, please clone/download the Project Chrono 10.0 tagged with `DiffPhysCam` from [here](https://github.com/uwsbel/chrono-wisc/tree/DiffPhysCam), which is a specific version for reproducing results in this paper.

* And then, please follow the [Installation Guides](https://api.projectchrono.org/10.0.0/install_guides.html) to install Project Chrono 10.0. CUDA 12.3 is used for building. Notice that in the Cmake or Cmake-GUI interface, you need to enable the [Irrlicht](https://api.projectchrono.org/10.0.0/module_irrlicht_installation.html), [**Sensor**](https://api.projectchrono.org/10.0.0/module_sensor_installation.html), and [**Vehicle**](https://api.projectchrono.org/10.0.0/module_vehicle_installation.html) modules. And when using the Sensor module, you need to enable the **USE_SENSOR_NVRTC**, **USE_SENSOR_OPENEXR**, and **USE_SENSOR_OPTIX** features. OptiX 9.0 is used here. Besides, please also enable **BUILD_DEMOS** to run the demo code.

Code of the simulation demo is put in `chrono-wisc/src/demos/sensor/demo_SEN_HMMWV_MystVillage.cpp`. Before `make`, please edit `demo_SEN_HMMWV_MystVillage.cpp`. Please change the `env_light_dir` and `village_mesh_dir` variables to meet the path of your `DiffPhysCam_Data` folder on your machine.


### Step 2: Run the demo C++ program
* . After following the official instructions provided in the link above, go to the `bin` folder in your build folder, say `<your_build_folder>/bin/`, and create blank folders structured as follows,
```
bin/
└─ HMMWV_MystVillage/
   ├─ sun_090_BirdViewer/
   ├─ sun_090_DepthCam/
   ├─ sun_090_FrontCam/
   ├─ sun_180_BirdViewer/
   ├─ sun_180_DepthCam/
   ├─ sun_180_FrontCam/
   ├─ sun_270_BirdViewer/
   ├─ sun_270_DepthCam/
   └─ sun_270_FrontCam/
```

Stay in `<your_build_folder>/bin/`, and run each line of the following command and copy the output data as instructions below

```bash
./demo_SEN_HMMWV_MystVillage 256 270 7 --use_denoiser --save
```
* Copy `frame_0.png` to `frame_180.png` in `sun_270_BirdViewer/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/bird_viewer/`
* Copy `frame_0.exr` to `frame_180.exr` in `sun_270_DepthCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/depth_maps/`
* Copy `frame_0.png` to `frame_180.png` in `sun_270_FrontCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/radiances/`

```bash
./demo_SEN_HMMWV_MystVillage 256 180 7 --use_denoiser --save
```
* Copy `frame_181.png` to `frame_360.png` in `sun_180_BirdViewer/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/bird_viewer/`
* Copy `frame_181.exr` to `frame_360.exr` in `sun_180_DepthCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/depth_maps/`
* Copy `frame_181.png` to `frame_360.png` in `sun_180_FrontCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/radiances/`

```bash
./demo_SEN_HMMWV_MystVillage 256 180 1.75 --use_denoiser --save
```
* Copy `frame_361.png` to `frame_540.png` in `sun_180_BirdViewer/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/bird_viewer/`
* Copy `frame_361.exr` to `frame_540.exr` in `sun_180_DepthCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/depth_maps/`
* Copy `frame_361.png` to `frame_540.png` in `sun_180_FrontCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/radiances/`

```bash
./demo_SEN_HMMWV_MystVillage 256 090 1.75 --use_denoiser --save
```
* Copy `frame_541.png` to `frame_720.png` in `sun_090_BirdViewer/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/bird_viewer/`
* Copy `frame_541.exr` to `frame_720.exr` in `sun_090_DepthCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/depth_maps/`
* Copy `frame_541.png` to `frame_720.png` in `sun_090_FrontCam/` to `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/radiances/`


### Step 3: Synthesize images using radiances and depth maps
Go back to `DiffPhysCam-CamCaliExp/Src/`, and run
```bash
python get_calibtated_cam_output.py --cond SimExperiment --defocus_type gaussian
```
The synthetic images with various camera optical artifacts will be saved in `DiffPhysCam_Data/NovelViewSynthesis_Data/SimExperiment/imgs/`. Some examples are chronologically presented in Fig. 22.

---

## 💬 Questions?

Please raise issues here if you have any questions.

Or contact through email: bchen293 at wisc dot edu.

---

## ⚖️ License

This repository is released under the **BSD 3-Clause License**, see [LICENSE](LICENSE).
