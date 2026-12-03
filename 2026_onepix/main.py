# %%
# -*- coding: utf-8 -*-
"""
Created on Tue May 19 09:02:55 2026

@author: ducros
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import math

# %% Download measurements from tomoradio warehouse into './data/'
# https://tomoradio-warehouse.creatis.insa-lyon.fr/#folder/6a1087225363131190d01863

# Path to the project folder
project_root = r"./data/ONE-PIX_raw_acquisition_"
suffix = '19_01_2026_16-21-39'

# Recent
#suffix = '23_11_2026_17-14-06'
suffix = '23_11_2026_17-02-53'

filename = project_root + suffix + '/spectra_' + suffix + '.npy'
spectra = np.load(filename)

filename = project_root + suffix + '/patterns_order_' + suffix + '.npy'
pattern_order = np.load(filename)

#%% System matrix A such that m = A f
# The 2D tern (i,j) Hadamard matrix. Positive and negative parts are
# Hpos = (1 + h_i h_j^T)/2 and Hneg = (1 - h_i h_j^T)/2, with values in {0,1}.
# f is the N x N image flattened in row-major order (f.reshape(N, N)).
from spyrit.core.torch import walsh_matrix_2d

N_img = 32
H2 = walsh_matrix_2d(N_img) 

A_pos = (H2 + 1)/2
A_neg = (1 - H2)/2
A = torch.zeros((len(pattern_order), N_img**2), dtype=torch.float32)
A[0::2, :] = A_pos
A[1::2, :] = A_neg
print("A", A.shape, f"(image {N_img}x{N_img})")

# Sanity check: least-squares reconstruction of one spectral channel
f_ls = torch.linalg.lstsq(A, torch.from_numpy(spectra[:, 600]))[0]
f_ls = f_ls.reshape(N_img, N_img)
plt.figure()
plt.imshow(f_ls, cmap='gray')
plt.title("lstsq(A, m), channel 600")
plt.colorbar()

# Sanity check: 
f_ls = torch.linalg.lstsq(A_pos, torch.from_numpy(spectra[::2, 600]))[0]
f_ls = f_ls.reshape(N_img, N_img)
f_ls[0,0] = 0
plt.figure()
plt.imshow(f_ls, cmap='gray')
plt.title("lstsq(A+, m+), channel 600")
plt.colorbar()

f_ls = torch.linalg.lstsq(A_neg, torch.from_numpy(spectra[1::2, 600]))[0]
f_ls = f_ls.reshape(N_img, N_img)
f_ls[0,0] = 0
plt.figure()
plt.imshow(f_ls, cmap='gray')
plt.title("lstsq(A-, m-), channel 600")
plt.colorbar()

f_ls = torch.linalg.lstsq(H2, torch.from_numpy(spectra[::2, 600] - spectra[1::2, 600]))[0]
f_ls = f_ls.reshape(N_img, N_img)
f_ls[0,0] = 0
plt.figure()
plt.imshow(f_ls, cmap='gray')
plt.title("lstsq(A+-A-, m+-m-), channel 600")
plt.colorbar()

#%% Download UNet denoiser from tomoradio warehouse 
# https://tomoradio-warehouse.creatis.insa-lyon.fr/#item/67221558f03a54733161e95f
# This is the same network as is SPyRiT's tutorial 5
# https://spyrit.readthedocs.io/en/3.1.1/gallery/tuto_05_dcnet.html
#
# Note: We used a denoiser trainned to remove artefacts from an image that was 
# reconstructed from only 1024 64x64 Hadamard measurements. Patterns with the 
# largest energies computed on STL10 are retained. These patterns 
# are not those we used for acquisition. 

model_root = r"./model/"
cnn_model_path = model_root + 'tuto5_dc-net_unet_stl10_N0_100_N_64_M_1024_epo_30_lr_0.001_sss_10_sdr_0.5_bs_512_reg_1e-07_light.pth'
print("CNN model:", cnn_model_path)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Mandatory as the denoiser was trained with images with values in the range 
# (-1, 1), whereas our images are in the range (0, 1).  

from spyrit.core.prep import Rerange
from spyrit.core.nnet import Unet
from typing import OrderedDict

rerange = Rerange((0, 1), (-1, 1))
denoiser = OrderedDict(
    {"rerange": rerange, "denoi": Unet(), "rerange_inv": rerange.inverse()}
)
denoiser = torch.nn.Sequential(denoiser)

from spyrit.core.train import load_net
load_net(cnn_model_path, denoiser, device, strict=False)
        
#%% Measurement, preprocessing, and reconstruction operators
# We consider the problem of reconstructing a 64x64 image from only 1024 
# measurements. The measurements corresponds to "low frequency" Hadamard 
# patters obtained by "square" subsampling in the Hadamard domain.
from spyrit.core.meas import HadamSplit2d

# Measurement operator
Ord_rec = torch.ones((64, 64), dtype=torch.float32)

# square low-frequency subsampling
n_sub = math.ceil(32)
Ord_rec[:, n_sub:] = 0
Ord_rec[n_sub:, :] = 0

M = n_sub**2
N = 64

acqu = HadamSplit2d(N, M, Ord_rec)

# Preprocessing operator
from spyrit.core.prep import UnsplitRescaleEstim
prep = UnsplitRescaleEstim(acqu, use_fast_pinv=True)

# Pseudo-inverse reconstruction operator
from spyrit.core.recon import PinvNet
pinet = PinvNet(acqu, prep, device=device)

# Denoised completion reconstruction operator
from spyrit.core.recon import PinvNet, DCNet

# Load covariance matrix (measurement domain) from tomoradio warehouse
# https://tomoradio-warehouse.creatis.insa-lyon.fr/#item/672207cbf03a54733161e95c
# Division by 4 as covariance was computed using images with values in the range 
# (-1, 1), whereas we consider images with values in the range (0, 1) here.  

cov_path = model_root + '/tuto5_Cov_64x64.pt' 
Cov = torch.load(cov_path, weights_only=True)
Cov /= 4 

print("Sigma : ", Cov.shape)
dcnet = DCNet(acqu, 
              prep, 
              sigma=Cov, 
              device= device,
              denoi=denoiser)

dcnet.eval()

#%% Subsample the measurements a posteriori
from spyrit.misc.sampling import reorder, Permutation_Matrix

Ord_acq = np.ones((32, 32))
Perm_acq = Permutation_Matrix (Ord_acq).T
Perm_rec = Permutation_Matrix (Ord_rec)

# 
m = reorder(spectra, Perm_acq, Perm_rec)
print("m", m.shape) 


m_torch = torch.Tensor(m[:2*M, :]).to(device)           # [2048, 1289]
m_torch = m_torch.T                                     # [1289, 2048]
m_torch = m_torch[:, None, :]      # or m_torch = torch.unsqueeze(m_torch, 1)

print("m_torch", m_torch.shape) 
    
#%% Reconstruction
with torch.no_grad():
    rec_pi =  pinet.reconstruct(m_torch)
    rec_dc =  dcnet.reconstruct_pinv(m_torch)
    rec =  dcnet.reconstruct(m_torch)

# denormalise
rec_pi = prep.alpha * rec_pi.squeeze()
rec_dc = prep.alpha * rec_dc.squeeze()
rec = prep.alpha * rec.squeeze()

rec_pi = torch.permute(rec_pi, (1, 2, 0))           # (64, 64, 1289)    
rec_dc = torch.permute(rec_dc, (1, 2, 0))           # (64, 64, 1289)    
rec = torch.permute(rec, (1, 2, 0))                 # (64, 64, 1289)

# %% Plot

# Choose spectral index (from 0 to 1288)
ind_list = [200, 600, 950]

# Show the reconstructed cube layer

fig, axs = plt.subplots(3, len(ind_list), ) #figsize=(10,5)

for i, ind in enumerate(ind_list):
    
    im = axs[0,i].imshow(rec_pi[:, :, ind].cpu(), cmap='gray')
    axs[0,i].set_title(f"Pinv {ind}")
    plt.colorbar(im, ax=axs[0,i])
    
    im = axs[1,i].imshow(rec_dc[:, :, ind].cpu(), cmap='gray')
    axs[1,i].set_title(f"DC {ind}")
    plt.colorbar(im, ax=axs[1,i])
    
    # Show the reconstructed cube layer
    im = axs[2,i].imshow(rec[:, :, ind].cpu(), cmap='gray')
    axs[2,i].set_title(f"DC+Unet {ind}")
    plt.colorbar(im, ax=axs[2,i])

# %%
