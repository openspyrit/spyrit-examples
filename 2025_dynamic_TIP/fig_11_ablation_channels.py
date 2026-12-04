# %% Import bib
import torch
import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path

from spyrit.misc.disp import torch2numpy
import spyrit.core.torch as spytorch
from spyrit.misc.statistics import Cov2Var
from spyrit.core.meas import HadamSplit2d, DynamicHadamSplit2d
from spyrit.core.prep import Unsplit
from spyrit.misc.color import plot_hs

from spyrit.misc.dual_arm import ComputeHomography, recalibrate, MotionFieldProjector
from spyrit.misc.load_data import read_acquisition, download_girder
from spyrit.misc.disp import blue_box, get_frame, save_motion_video, save_field_video


# %% Set params and download data if needed
paths_params = json.load(open("paths.json"))

save_fig = paths_params.get("save_fig")
results_root = Path(paths_params.get("results_root")) / Path('expe')
data_root = Path(paths_params.get("data_root")) / Path('2025-12-05_motion_color')

homo_folder = Path('homography/')  # folder where the homography files are saved/loaded

dtype = torch.float32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

url_pilot = "https://pilot-warehouse.creatis.insa-lyon.fr/api/v1"
id_files = [
    "6932b461655717d26a63a7d1",  # obj_cat_bicolor_motion_rot_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1
    "6932b240655717d26a63a794",  # obj_cat_bicolor_no_motion_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1
    "6932af51655717d26a63a774"  # obj_nothing_source_white_LED_Walsh_im_64x64_ti_1ms_zoom_x1
]
try:
    download_girder(url_pilot, id_files, data_root, gc_type="folder")
except Exception as e:
    print("Unable to download from the Pilot warehouse")
    print(e)


# %% Get exp order from Tomoradio warehouse
n_acq = 64
url_tomoradio = "https://tomoradio-warehouse.creatis.insa-lyon.fr/api/v1"
local_folder = Path('stats') 
id_files = [
    "6924762104d23f6e964b1441"  # 64x64 Cov_acq.npy
]
try:
    download_girder(url_tomoradio, id_files, local_folder)
except Exception as e:
    print("Unable to download from the Tomoradio warehouse")
    print(e)

Cov_acq = np.load(local_folder / ('Cov_{}x{}'.format(n_acq, n_acq) + '.npy'))
Ord_acq = Cov2Var(Cov_acq)
Ord = torch.from_numpy(Ord_acq)


# %% DETERMINE HOMOGRAPHY
n = 64
n_acq = 64
data_folder = Path('obj_cat_bicolor_no_motion_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1')
data_file_prefix = 'obj_cat_bicolor_no_motion_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1'

read_homography = False
save_homography = False
snapshot = True  
kp_method = "sift"
read_hand_kp = False

homography_finder = ComputeHomography(data_root, data_folder, data_file_prefix, n, n_acq)

homography_x1 = homography_finder(kp_method, homo_folder=homo_folder, read_homography=read_homography, 
                               save_homography=save_homography, read_hand_kp=read_hand_kp, snapshot=snapshot,
                               show_calib=True)

homography_x1 = homography_x1.to(dtype=dtype, device=device)



# %% READ DATA
n = 64
n_acq = 64

N = n ** 2
M = N

data_folder = Path('obj_cat_bicolor_motion_rot_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1')
data_file_prefix = 'obj_cat_bicolor_motion_rot_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1'

metadata, meas = read_acquisition(data_root, data_folder, data_file_prefix)

acquisition_parameters = metadata[1]
cam_parameters = metadata[-1]

wavelengths = torch.from_numpy(acquisition_parameters.wavelengths)
patterns = np.array(acquisition_parameters.patterns)
T = acquisition_parameters.total_callback_acquisition_time_s
# zoom_factor = acquisition_parameters.pattern_compression 
zoom_factor = int(data_file_prefix[-1])  # set like this for now but ideally it would be in the metadata
# zoom_factor = acquisition_parameters.zoom  

## UPDATE homography according to compression factor
c1 = (n - 1) / 2
c2 = (n - 1) / 2
zoom_homography = torch.tensor([[zoom_factor, 0, (1 - zoom_factor) * c1],
                                [0, zoom_factor, (1 - zoom_factor) * c2],
                                [0, 0, 1]], dtype=dtype, device=device)

homography = zoom_homography @ homography_x1

n_wav = 8  # number of spectral channels to reconstruct
strategy = 'slice'  # 'slice' or 'bin'

meas2_torch = torch.from_numpy(meas).to(dtype=dtype, device=device)

y1_pan = meas2_torch.mean(dim=1).view(1, -1)

if strategy == 'bin':
    # Bin spectral channels, with each bin covering consecutive slices
    win_size = meas2_torch.shape[1] // n_wav
    y1_exp = torch.stack([
        meas2_torch[:, i * win_size : (i + 1) * win_size].mean(dim=1)
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * win_size : (i + 1) * win_size].mean()
        for i in range(n_wav)
    ], dim=0).numpy()

elif strategy == 'slice':
    # Select specific slices for each spectral channel
    win_size = meas2_torch.shape[1] // n_wav
    indices = [i * win_size - win_size // 2 - 1 for i in range(1, n_wav + 1)]
    y1_exp = meas2_torch[:, indices].moveaxis(-1, 0)
    wav = wavelengths[indices].numpy()

else:
    raise ValueError("Invalid strategy. Choose 'bin' or 'slice'.")



# %% PREP OP
prep_op = Unsplit()
y2_exp = prep_op(y1_exp)
y2_pan = prep_op(y1_pan)


# %% STATIC RECO
meas_op_stat = HadamSplit2d(M=M, h=n, order=Ord, dtype=dtype, device=device) 

f_stat = meas_op_stat.fast_pinv(y2_pan)

f_stat_hs = meas_op_stat.fast_pinv(y2_exp)


# %% Plot STATIC RECO (spectral)
if n_wav > 1:
    f_stat_np = torch2numpy(f_stat_hs.moveaxis(0, -1))
    f_stat_np = np.rot90(f_stat_np, 2)

    plot_hs(strategy, f_stat_np, wav, suptitle="Static Reconstruction - Spectral Bands", save_fig=save_fig, 
            results_root=results_root, data_folder=data_folder, colorbar_format='%.1f')


#%% load empty acquisition for dynamic flat-field correction
data_folder_white = 'obj_nothing_source_white_LED_Walsh_im_64x64_ti_1ms_zoom_x1'
data_file_prefix_white = 'obj_nothing_source_white_LED_Walsh_im_64x64_ti_1ms_zoom_x1'

_, meas_empty = read_acquisition(data_root, data_folder_white, data_file_prefix_white)

# Process measurements
meas_empty_torch = torch.from_numpy(meas_empty).to(dtype=dtype, device=device)
y_empty = torch.mean(meas_empty_torch, axis=1).view(1, -1)
y_empty_diff = prep_op(y_empty)

# Reconstruct SP image
w = meas_op_stat.fast_pinv(y_empty_diff)

zoom_homography_inv = torch.linalg.inv(zoom_homography)
w = recalibrate(w.unsqueeze(0), (n, n), zoom_homography_inv, amp_max=0)

# w = None  # for now no flat-field correction, we forgot to do it unfortunately

# %% DEFORMATION FILES
deform_root = Path(paths_params.get("data_root")) / Path('omigod_res/color_cat')

deform_folder = data_folder
deform_prefix = 'rot'

id_files = [
    "695e67904c0b0d3d4bc70120",  # obj_cat_bicolor_motion_rot_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1 deformations fields
]
try:
    download_girder(url_tomoradio, id_files, deform_root, gc_type="folder")
except Exception as e:
    print("Unable to download from the Tomoradio warehouse")
    print(e)

# %% ESTIM MOTION FROM CMOS CAMERA
amp_max = 10
l = n + 2 * amp_max
translation = (0, 0)
frame_ref = 0 # frame ref in CMOS referential
n_ppg = 16
# n_ppg = cam_parameters.gate_period

projector = MotionFieldProjector(deform_root / deform_folder, deform_prefix, n, M, n_ppg, T, 
                        frame_ref=frame_ref, homography=homography, translation=translation,
                        dtype=dtype, device=torch.device('cpu'))



# %% CMOS REFERENCE FRAME
full_path = data_root / data_folder / (data_file_prefix + '_video.avi')
movie = str(full_path)
g_frame0 = get_frame(movie, frame_ref)

homography_inv = torch.linalg.inv(homography)
g_frame0 = torch.from_numpy(g_frame0).unsqueeze(0).unsqueeze(0)
g_frame0 = g_frame0.to(dtype=dtype, device=device)
img_cmos_calibrated = recalibrate(g_frame0, (l, l), homography_inv, amp_max=amp_max)
img_cmos_calibrated_np = np.rot90(torch2numpy(img_cmos_calibrated[0, 0]), 2)

plt.imshow(img_cmos_calibrated_np, cmap='gray')
plt.title('CMOS reference frame')


# %% Params
forme_interp = 'bilinear'

l = n + 2 * amp_max
L = l ** 2

time_dim = 1

eta = 1e-2
eta_in_X = 1e-2


# %%
y2_exp = y2_exp.to('cpu')  # send to cpu for linalg operations
y2_pan = y2_pan.to('cpu')  # send to cpu for linalg operations

meas_op = DynamicHadamSplit2d(time_dim=time_dim, h=n, M=M, order=Ord, img_shape=(l, l),
                              white_acq=w, dtype=dtype, device=device)

# %% CALC FINITE DIFFERENCE MATRIX
Dx, Dy = spytorch.neumann_boundary((n, n))
D2_in_X = Dx.T @ Dx + Dy.T @ Dy

Dx, Dy = spytorch.neumann_boundary((l, l))
D2 = Dx.T @ Dx + Dy.T @ Dy
del Dx, Dy

D2_in_X, D2 = D2_in_X.type(dtype=dtype), D2.type(dtype=dtype)


# %% ######### PATTERN WARPING DYNAMIC MEASUREMENT MATRIX #########
warping = 'pattern'
def_field = projector(warping=warping, amp_max=amp_max).to(device)
meas_op.build_dynamic_forward(def_field, warping=warping, mode=forme_interp)

H_dyn = meas_op.H_dyn
H_dyn_in_X = H_dyn.reshape((H_dyn.shape[0], l, l))[:, amp_max:-amp_max, amp_max:-amp_max].reshape((H_dyn.shape[0], n**2))

#%% Save deformation field as quiver plot video
if save_fig:
    path_fig = results_root / data_folder
    Path(path_fig).mkdir(parents=True, exist_ok=True)
    video_path = path_fig / 'deformation_quiver.mp4'

    n_frames = 200
    step = 6  # subsampling for arrows
    fps = 30

    save_field_video(def_field, video_path, n_frames=n_frames, step=step, fps=fps, figsize=(6, 6), dpi=200, scale=1, fs=16,
                     amp_max=amp_max, box_color='blue', box_linewidth=2)

# %% send to cpu for linalg operations
H_dyn, H_dyn_in_X = H_dyn.to('cpu'), H_dyn_in_X.to('cpu') # send to cpu for linalg operations

s = torch.linalg.svdvals(H_dyn)
cond = s[0]/s[-1]
print(f'H_dyn spectrum is [{s[-1]:.2f}, {s[0]:.2f}] (condition number: {cond:.2e})')
norm = s[0]

s = torch.linalg.svdvals(H_dyn_in_X)
cond_in_X = s[0]/s[-1]
print(f'H_dyn_in_X spectrum is [{s[-1]:.2f}, {s[0]:.2f}] (condition number: {cond_in_X:.2e})')
norm_in_X = s[0]

# %% RECO WITH LAPACK (LU factorization)
f_wh_Xext = torch.linalg.solve(H_dyn.T @ H_dyn + eta * norm ** 2 * D2, H_dyn.T @ y2_pan.T)
f_wh_X = torch.linalg.solve(H_dyn_in_X.T @ H_dyn_in_X + eta_in_X * norm_in_X ** 2 * D2_in_X, H_dyn_in_X.T @ y2_pan.T)

if save_fig:
    path_fig = results_root / data_folder
    Path(path_fig).mkdir(parents=True, exist_ok=True)
    params = {
        "eta": float(eta),
        "eta_in_X": float(eta_in_X),
        "norm": float(norm),
        "norm_in_X": float(norm_in_X),
        "condition_number_H_dyn": float(cond),
        "condition_number_H_dyn_in_X": float(cond_in_X),
    }

    with open(str(path_fig / f"reco_{warping}_params.json"), "w") as f:
        json.dump(params, f, indent=2)


# %% ######### IMAGE WARPING DYNAMIC MEASUREMENT MATRIX #########
warping = 'image'
def_field = projector(warping=warping, amp_max=amp_max).to(device)
meas_op.build_dynamic_forward(def_field, warping=warping, mode=forme_interp)

H_dyn = meas_op.H_dyn
H_dyn_in_X = H_dyn.reshape((H_dyn.shape[0], l, l))[:, amp_max:-amp_max, amp_max:-amp_max].reshape((H_dyn.shape[0], n**2))

#%% Save deformation field as quiver plot video
if save_fig:
    path_fig = results_root / data_folder
    Path(path_fig).mkdir(parents=True, exist_ok=True)
    video_path = path_fig / 'deformation_inv_quiver.mp4'

    n_frames = 200
    step = 6  # subsampling for arrows
    fps = 30

    save_field_video(def_field, video_path, n_frames=n_frames, step=step, fps=fps, figsize=(6, 6), dpi=200, scale=1, fs=16,
                     amp_max=amp_max, box_color='blue', box_linewidth=2)



# %% send to cpu for linalg operations
H_dyn, H_dyn_in_X = H_dyn.to('cpu'), H_dyn_in_X.to('cpu') # send to cpu for linalg operations

s = torch.linalg.svdvals(H_dyn)
cond = s[0]/s[-1]
print(f'H_dyn spectrum is [{s[-1]:.2f}, {s[0]:.2f}] (condition number: {cond:.2e})')
norm = s[0]

s = torch.linalg.svdvals(H_dyn_in_X)
cond_in_X = s[0]/s[-1]
print(f'H_dyn_in_X spectrum is [{s[-1]:.2f}, {s[0]:.2f}] (condition number: {cond_in_X:.2e})')
norm_in_X = s[0]


# %% RECO WITH LAPACK (LU factorization)
f_wf_Xext = torch.linalg.solve(H_dyn.T @ H_dyn + eta * norm ** 2 * D2, H_dyn.T @ y2_pan.T)
f_wf_X = torch.linalg.solve(H_dyn_in_X.T @ H_dyn_in_X + eta_in_X * norm_in_X ** 2 * D2_in_X, H_dyn_in_X.T @ y2_pan.T)

f_wf_Xext_hs = torch.linalg.solve(H_dyn.T @ H_dyn + eta * norm ** 2 * D2, H_dyn.T @ y2_exp.T)


if save_fig:
    path_fig = results_root / data_folder
    Path(path_fig).mkdir(parents=True, exist_ok=True)
    params = {
        "eta": float(eta),
        "eta_in_X": float(eta_in_X),
        "norm": float(norm),
        "norm_in_X": float(norm_in_X),
        "condition_number_H_dyn": float(cond),
        "condition_number_H_dyn_in_X": float(cond_in_X),
    }

    with open(str(path_fig / f"reco_{warping}_params.json"), "w") as f:
        json.dump(params, f, indent=2)


# %% Fig. 
f_wide_stat = np.pad(np.rot90(f_stat.mean(axis=0).cpu().numpy(), 2), ((amp_max, amp_max), (amp_max, amp_max)))
f_wh_X_np = np.pad(np.rot90(torch2numpy(f_wh_X.mean(axis=1)).reshape((n, n)), 2), ((amp_max, amp_max), (amp_max, amp_max)))
f_wf_X_np = np.pad(np.rot90(torch2numpy(f_wf_X.mean(axis=1)).reshape((n, n)), 2), ((amp_max, amp_max), (amp_max, amp_max)))

f_cmos_ref = np.rot90(torch2numpy(img_cmos_calibrated.squeeze()), 2)
f_wh_Xext_np = np.rot90(torch2numpy(f_wh_Xext.mean(axis=1)).reshape((l, l)), 2)
f_wf_Xext_np = np.rot90(torch2numpy(f_wf_Xext.mean(axis=1)).reshape((l, l)), 2)


fs = 30

fig, ax = plt.subplots(2, 3,  figsize=(15, 10))

ax[0, 0].imshow(blue_box(f_wide_stat, amp_max=amp_max))
ax[0, 0].set_title('(a) Static', fontsize=fs)
ax[0, 0].axis('off')

ax[0, 1].imshow(blue_box(f_wh_X_np, amp_max=amp_max))
ax[0, 1].set_title('(b) wh in X', fontsize=fs)
ax[0, 1].axis('off')

ax[0, 2].imshow(blue_box(f_wf_X_np, amp_max=amp_max))
ax[0, 2].set_title('(c) wf in X', fontsize=fs)
ax[0, 2].axis('off')

ax[1, 0].imshow(blue_box(f_cmos_ref, amp_max=amp_max))
ax[1, 0].set_title('(d) CMOS', fontsize=fs)
ax[1, 0].axis('off')

ax[1, 1].imshow(blue_box(f_wh_Xext_np, amp_max=amp_max))
ax[1, 1].set_title('(e) wh in X ext', fontsize=fs)
ax[1, 1].axis('off')

ax[1, 2].imshow(blue_box(f_wf_Xext_np, amp_max=amp_max))
ax[1, 2].set_title('(f) wf in X ext', fontsize=fs)
ax[1, 2].axis('off')

plt.tight_layout()
if save_fig:
    path_fig = results_root / data_folder
    Path(path_fig).mkdir(parents=True, exist_ok=True)
    plt.savefig(path_fig / f'overview.png', dpi=300)
plt.show()

# %% Recover video from reference frame and deformation field
if save_fig:
    x_rec_video = def_field(f_wf_Xext.mean(axis=1).view((1, 1, l, l)).to(dtype=dtype, device=device), 0, 2 * M, mode='bilinear')
    x_rec_video = torch.rot90(x_rec_video, k=2, dims=(-2, -1))

    path_fig = results_root / data_folder
    path_fig.mkdir(parents=True, exist_ok=True)
    video_path = path_fig / f'video_rec.mp4'

    total_time_acq = acquisition_parameters.total_callback_acquisition_time_s
    fps = int(x_rec_video.shape[time_dim] / total_time_acq)

    save_motion_video(x_rec_video, video_path, amp_max, fps=fps)



# %% Spectral plots (change f_dyn if needed)
f_dyn = f_wf_Xext_hs  # change if needed

if n_wav > 1:
    f_dyn_np = np.rot90(torch2numpy(f_dyn.reshape((l, l, n_wav))), 2)

    plot_hs(strategy, f_dyn_np, wav, suptitle="Dynamic Reconstruction - Spectral Bands", save_fig=save_fig, 
            results_root=results_root, data_folder=data_folder, colorbar_format='%.1f')



# %% save as pdfs.
if save_fig:
    path_fig = results_root / data_folder
    Path(path_fig).mkdir(parents=True, exist_ok=True)

    # (a) Static reconstruction (wide)
    plt.imsave(path_fig / f'fig_a_static_amp{amp_max}_frame{frame_ref}.pdf', 
               blue_box(f_wide_stat, amp_max=amp_max))

    # (b) wh in X
    plt.imsave(path_fig / f'fig_b_wh_in_X_amp{amp_max}_frame{frame_ref}.pdf',
               blue_box(f_wh_X_np, amp_max=amp_max))

    # (c) wf in X
    plt.imsave(path_fig / f'fig_c_wf_in_X_amp{amp_max}_frame{frame_ref}.pdf',
               blue_box(f_wf_X_np, amp_max=amp_max))

    # (d) CMOS reference
    plt.imsave(path_fig / f'fig_d_cmos_amp{amp_max}_frame{frame_ref}.pdf', 
               blue_box(f_cmos_ref, amp_max=amp_max), cmap='gray')

    # (e) wh in X ext
    plt.imsave(path_fig / f'fig_e_wh_in_X_ext_amp{amp_max}_frame{frame_ref}.pdf',
               blue_box(f_wh_Xext_np, amp_max=amp_max))

    # (f) wf in X ext
    plt.imsave(path_fig / f'fig_f_wf_in_X_ext_amp{amp_max}_frame{frame_ref}.pdf',
               blue_box(f_wf_Xext_np, amp_max=amp_max))


# %%
