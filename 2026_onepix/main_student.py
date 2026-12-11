# %%
# -*- coding: utf-8 -*-
"""
TP GE-5-TDSI -- Imagerie hyperspectrale single-pixel (ONE-PIX)
Reconstruction d'une image a partir des mesures de Hadamard.

Les lignes marquees TODO sont a completer (voir les questions de la
section "Reconstruction avancee" du sujet).
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import math

# %% Load measurements
# Path to the acquisition folder
project_root = r"./data/ONE-PIX_raw_acquisition_"
suffix = '23_11_2026_17-02-53'

filename = project_root + suffix + '/spectra_' + suffix + '.npy'
spectra = np.load(filename)

filename = project_root + suffix + '/patterns_order_' + suffix + '.npy'
pattern_order = np.load(filename)

#%% Least-squares reconstruction (eq:mc in the TP)
from spyrit.core.torch import walsh_matrix_2d

ind = 600       # spectral channel to display
m  = torch.from_numpy(spectra[::2, ind] - spectra[1::2, ind])
N_img = 32
A = walsh_matrix_2d(N_img)  # system matrix, m = A f, f is the N_img x N_img image flattened

# TODO (question sur f_MC) : implementer la solution des moindres carres
f_ls = torch.zeros(N_img**2, dtype=m.dtype)
f_ls = f_ls.reshape(N_img, N_img)

# plot
plt.figure()
plt.imshow(f_ls, cmap='gray')
plt.title(f"least-squares solution, channel {ind}")
plt.colorbar()


#%% Tikhonov reconstruction (eq:tikhonov in the TP)
#   f_tik = argmin 1/2 ||m - Af||^2 + eta/2 (||Dx f||^2 + ||Dy f||^2)
from spyrit.core.torch import neumann_boundary

Dx, Dy = neumann_boundary((N_img, N_img))   # finite differences (Neumann boundary)

# TODO (question sur la solution explicite de Tikhonov) : construire les
# matrices et vecteurs necessaires au calcul de f_tik

# Reconstruction for different regularization parameters
eta_list = [0, 1e2, 1e3, 1e4]

f_tik = torch.empty((N_img**2,len(eta_list)))

for ii, eta in enumerate(eta_list):
    # TODO : calculer f_tik pour la valeur eta
    f_tik[:,ii] = torch.zeros(N_img**2)

# Plot
fig, axs = plt.subplots(1, len(eta_list), figsize=(4*len(eta_list), 3.5))
for ii, eta in enumerate(eta_list):
    f_tik_plot = f_tik[:,ii].reshape(N_img, N_img).numpy()
    im = axs[ii].imshow(f_tik_plot, cmap='gray')
    axs[ii].set_title(f"Tikhonov, eta = {eta:g}, channel {ind}")
    plt.colorbar(im, ax=axs[ii])

#%% TV reconstruction (eq:tv in the TP)
#   f_tv = argmin 1/2 ||m - Af||^2 + mu TV(f)
# with isotropic TV(f) = sum sqrt((Dx f)^2 + (Dy f)^2).

def tv_recon(f_0, mu, n_iter=500):
    """Solve argmin 1/2 ||f - f_0||^2 + mu TV(f) by Chambolle-Pock.
    f_0 has shape (N_img**2,) or (N_img**2, C) (column-wise denoising)."""
    if mu == 0:
        return f_0.clone()
    Dxs, Dys = Dx.to_sparse(), Dy.to_sparse()
    tau = sigma = 0.99 / math.sqrt(8)      # tau * sigma * ||[Dx; Dy]||^2 < 1
    f = f_0.clone()
    f_bar = f.clone()
    px = torch.zeros_like(f)
    py = torch.zeros_like(f)
    for _ in range(n_iter):
        # dual step: projection onto the pointwise l2 ball of radius mu
        px = px + sigma * (Dxs @ f_bar)
        py = py + sigma * (Dys @ f_bar)
        scale = torch.clamp(torch.sqrt(px**2 + py**2) / mu, min=1)
        px, py = px / scale, py / scale
        # primal step: prox of 1/2 ||f - f_0||^2
        f_old = f
        f = (f - tau * (Dxs.T @ px + Dys.T @ py) + tau * f_0) / (1 + tau)
        f_bar = 2 * f - f_old
    return f

# TV reconstruction for different regularization parameters
mu_list = [i * 10 for i in eta_list]

f_ls_vec = f_ls.flatten()

f_tv = torch.empty((N_img**2,len(mu_list)))
for ii, mu in enumerate(mu_list):
    # TODO (question sur eq:tv-denoise) : quel parametre de regularisation
    # faut-il passer a tv_recon pour obtenir la solution de eq:tv ?
    reg = mu
    f_tv[:,ii] = tv_recon(f_ls_vec, reg)

# plot
fig, axs = plt.subplots(1, len(mu_list), figsize=(4*len(mu_list), 3.5))

for ii, mu in enumerate(mu_list):
    f_tv_plot = f_tv[:,ii].reshape(N_img, N_img).numpy()
    im = axs[ii].imshow(f_tv_plot, cmap='gray')
    axs[ii].set_title(f"TV, mu = {mu:.4g}, channel {ind}")
    plt.colorbar(im, ax=axs[ii])
