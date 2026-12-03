# /!\ This script needs to be run after saving the spectra from fig_11_spectra.py

# %% Import bib
import torch
import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path

from spyrit.misc.load_data import read_acquisition, download_girder


# %% Set params and download data if needed
paths_params = json.load(open("spyrit-examples/2025_dynamic_TIP/paths.json"))

save_fig = paths_params.get("save_fig")
results_root = Path(paths_params.get("results_root")) / Path('expe')
data_root = Path(paths_params.get("data_root")) / Path('2026-06-11_bicolor_filter_charac')

homo_folder = Path('homography/')  # folder where the homography files are saved/loaded

dtype = torch.float32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

url_pilot = "https://pilot-warehouse.creatis.insa-lyon.fr/api/v1"
id_files = [
    "6a2ac375c392eb77b9ec0c77",  # obj_nothing_green_filter_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1
    "6a2ac426c392eb77b9ec0c97",  # obj_nothing_green_red_filters_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1
    "6a2ac507c392eb77b9ec0cb7",  # obj_nothing_no_filters_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1
    "6a2ac30fc392eb77b9ec0c57"  # obj_nothing_red_filter_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1
]
try:
    download_girder(url_pilot, id_files, data_root, gc_type="folder")
except Exception as e:
    print("Unable to download from the Pilot warehouse")
    print(e)


# %% GREEN ACQ
data_file_prefix = 'obj_nothing_green_filter_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1'
data_folder = Path(data_file_prefix)

metadata, meas = read_acquisition(data_root, data_folder, data_file_prefix)

acquisition_parameters = metadata[1]
spectro_parameters = metadata[2]

t_stat = spectro_parameters.integration_time_ms

wavelengths = torch.from_numpy(acquisition_parameters.wavelengths)

n_wav = 128  # number of spectral channels to reconstruct
strategy = 'bin'  # 'slice' or 'bin'

meas2_torch = torch.from_numpy(meas).to(dtype=dtype, device=device)

if strategy == 'bin':
    # Bin spectral channels, with each bin covering consecutive slices
    bin_size = meas2_torch.shape[1] // n_wav
    spec_green = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].mean(dim=1)
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].mean()
        for i in range(n_wav)
    ], dim=0).numpy()

elif strategy == 'slice':
    # Select specific slices for each spectral channel
    bin_size = meas2_torch.shape[1] // n_wav
    spec_green = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].median(dim=1).values
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].median()
        for i in range(n_wav)
    ], dim=0).numpy()

else:
    raise ValueError("Invalid strategy. Choose 'bin' or 'slice'.")

spec_green = spec_green.mean(axis=1)


# %% RED ACQ
data_file_prefix = 'obj_nothing_red_filter_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1'
data_folder = Path(data_file_prefix)

_, meas = read_acquisition(data_root, data_folder, data_file_prefix)

meas2_torch = torch.from_numpy(meas).to(dtype=dtype, device=device)

if strategy == 'bin':
    # Bin spectral channels, with each bin covering consecutive slices
    bin_size = meas2_torch.shape[1] // n_wav
    spec_red = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].mean(dim=1)
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].mean()
        for i in range(n_wav)
    ], dim=0).numpy()

elif strategy == 'slice':
    # Select specific slices for each spectral channel
    bin_size = meas2_torch.shape[1] // n_wav
    spec_red = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].median(dim=1).values
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].median()
        for i in range(n_wav)
    ], dim=0).numpy()

else:
    raise ValueError("Invalid strategy. Choose 'bin' or 'slice'.")

spec_red = spec_red.mean(axis=1)


# %% GREEN + RED ACQ
data_file_prefix = 'obj_nothing_green_red_filters_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1'
data_folder = Path(data_file_prefix)

_, meas = read_acquisition(data_root, data_folder, data_file_prefix)

meas2_torch = torch.from_numpy(meas).to(dtype=dtype, device=device)

if strategy == 'bin':
    # Bin spectral channels, with each bin covering consecutive slices
    bin_size = meas2_torch.shape[1] // n_wav
    spec_green_red = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].mean(dim=1)
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].mean()
        for i in range(n_wav)
    ], dim=0).numpy()

elif strategy == 'slice':
    # Select specific slices for each spectral channel
    bin_size = meas2_torch.shape[1] // n_wav
    spec_green_red = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].median(dim=1).values
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].median()
        for i in range(n_wav)
    ], dim=0).numpy()

else:
    raise ValueError("Invalid strategy. Choose 'bin' or 'slice'.")

spec_green_red = spec_green_red.mean(axis=1)

# %% Lamp (WHITE) ACQ
data_file_prefix = 'obj_nothing_no_filters_source_white_LED_Walsh_im_64x64_ti_4ms_zoom_x1'
data_folder = Path(data_file_prefix)

_, meas = read_acquisition(data_root, data_folder, data_file_prefix)

meas2_torch = torch.from_numpy(meas).to(dtype=dtype, device=device)

if strategy == 'bin':
    # Bin spectral channels, with each bin covering consecutive slices
    bin_size = meas2_torch.shape[1] // n_wav
    spec_white = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].mean(dim=1)
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].mean()
        for i in range(n_wav)
    ], dim=0).numpy()

elif strategy == 'slice':
    # Select specific slices for each spectral channel
    bin_size = meas2_torch.shape[1] // n_wav
    spec_white = torch.stack([
        meas2_torch[:, i * bin_size : (i + 1) * bin_size].median(dim=1).values
        for i in range(n_wav)
    ], dim=1).moveaxis(-1, 0)

    wav = torch.stack([
        wavelengths[i * bin_size : (i + 1) * bin_size].median()
        for i in range(n_wav)
    ], dim=0).numpy()

else:
    raise ValueError("Invalid strategy. Choose 'bin' or 'slice'.")

spec_white = spec_white.mean(axis=1)

# %% plot ground truth spectra
plt.figure(figsize=(5.3, 5))

plt.plot(wav, spec_green.cpu(), label='Green', color='green', lw=1)
plt.plot(wav, spec_red.cpu(), label='Red', color='red', lw=1)
plt.plot(wav, spec_green_red.cpu(), label='Green+Red', color='orange', lw=1)
plt.plot(wav, spec_white.cpu(), label='Lamp', color='black', lw=1)

plt.xlabel("Wavelength (nm)", fontsize=18)
plt.ylabel("Intensity (a.u.)", fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.gca().ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.gca().yaxis.get_offset_text().set_fontsize(13)
plt.legend(fontsize=15)
plt.tight_layout()
if save_fig:
    path_fig = results_root / Path('fig_spec_filters')
    path_fig.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_fig / f'fig_spec_filters_all.pdf', bbox_inches='tight', pad_inches=0.1)
plt.show()


# %% plot ground truth spectra
plt.figure(figsize=(5.3, 5))

plt.plot(wav, spec_green.cpu(), label='green filter', color='green', lw=1)
plt.plot(wav, spec_red.cpu(), label='red filter', color='red', lw=1)

plt.xlabel("Wavelength (nm)", fontsize=18)
plt.ylabel("Intensity (a.u.)", fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.gca().ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.gca().yaxis.get_offset_text().set_fontsize(13)
plt.legend(fontsize=15)
plt.tight_layout()
if save_fig:
    path_fig = results_root / Path('fig_spec_filters')
    path_fig.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_fig / f'fig_spec_filters.pdf', bbox_inches='tight', pad_inches=0.1)
plt.show()


# %% read spectra from fig_11_spectra.py
path_fig = results_root / Path('fig_spec_color_cat') / Path('rot_x1')

if (path_fig / f'spec1_stat.npy').exists():
    spec1_stat = np.load(path_fig / f'spec1_stat.npy')
    spec2_stat = np.load(path_fig / f'spec2_stat.npy')
    spec1_dyn = np.load(path_fig / f'spec1_dyn.npy')
    spec2_dyn = np.load(path_fig / f'spec2_dyn.npy')
else:
    print("Loading dummy spectra. Run fig_11_spectra.py first with save_fig=True to save the spectra.")
    spec1_stat = np.ones((n_wav, 1))
    spec2_stat = np.ones((n_wav, 1))
    spec1_dyn = np.ones((n_wav, 1))
    spec2_dyn = np.ones((n_wav, 1))

# %% normalize all spectra (max normalization)
spec_green = spec_green / spec_green.max()
spec_red = spec_red / spec_red.max()

spec1_stat = spec1_stat / spec1_stat.max()
spec2_stat = spec2_stat / spec2_stat.max()
spec1_dyn = spec1_dyn / spec1_dyn.max()
spec2_dyn = spec2_dyn / spec2_dyn.max()

# %% plot normalized spectra
# linestyle = condition, so identity never rests on color alone
ls_filter, ls_stat, ls_dyn = '-', (0, (5, 1.6)), (0, (1.2, 1.4))

plt.figure(figsize=(5.3, 5))

plt.plot(wav, spec_green.cpu(), label='green filter', color='blue', ls=ls_filter, lw=1.4)
plt.plot(wav, spec1_stat, label='no motion 1', color='green', ls=ls_stat, lw=1.4)
plt.plot(wav, spec1_dyn, label='dynamic 1', color='gold', ls=ls_dyn, lw=1.4)

plt.plot(wav, spec_red.cpu(), label='red filter', color='purple', ls=ls_filter, lw=1.4)
plt.plot(wav, spec2_stat, label='no motion 2', color='red', ls=ls_stat, lw=1.4)
plt.plot(wav, spec2_dyn, label='dynamic 2', color='orange', ls=ls_dyn, lw=1.4)


plt.xlabel("Wavelength (nm)", fontsize=18)
# plt.ylabel("Intensity (a.u.)", fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.gca().ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.gca().yaxis.get_offset_text().set_fontsize(13)
plt.legend(fontsize=15)
plt.tight_layout()
if save_fig:
    path_fig = results_root / Path('fig_spec_filters')
    path_fig.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_fig / f'fig_spec_filters_compare_colorblind.pdf', bbox_inches='tight', pad_inches=0.1)
plt.show()

#%% plot normalized spectra
plt.plot(wav, (spec_green / spec_white).mean(axis=1).cpu(), color='green')
plt.plot(wav, (spec_red / spec_white).mean(axis=1).cpu(), color='red')
plt.plot(wav, (spec_green_red / spec_white).mean(axis=1).cpu(), color='orange')
plt.show()

