#%% Preamble

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path

# Directories (see project_structure.txt)
PROJECT_ROOT = Path(__file__).resolve().parent.parent # locate project root dir
DATA_DIR = PROJECT_ROOT / "data" # locate data folder
FIGURE_DIR = PROJECT_ROOT / "figures" / "Jpsi_inv_mass" # locate figures folder

#%% Load unbinned mass data

# Loading Jpsi_M.txt exported at end of 01_data_access.py, instead of handling
# the raw ROOT files again.

data = np.loadtxt(DATA_DIR / "2016_MagDown" / "Jpsi_M.txt")

#%% Construct histogram
counts, bin_edges = np.histogram(data, bins=200, range=(2950, 3200))

# bin centres = (max + min) / 2
bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2

# Checks:
# print(bin_edges)
# print(bin_centres) # bins are 1.25 MeV wide
# np.shape(counts) # expect (200,)

# Plot histogram
plt.figure(figsize=(10, 6))

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black")
# (Poisson uncertainties in y, let xerr = half of bin width)
# Restricted xaxis range lower end to 2995 as the 2950-3000 range is the
# partially-filled bin

plt.xlabel(r"$m_{J/\psi}$ [MeV/$c^2$]")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")

plt.xlim(2995, 3200)
# plt.tight_layout()
plt.show()