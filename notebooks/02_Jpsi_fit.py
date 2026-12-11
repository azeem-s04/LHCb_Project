#%% Preamble

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.optimize import curve_fit

import sys
from pathlib import Path

# Directories (see project_structure.txt)
PROJECT_ROOT = Path(__file__).resolve().parent.parent # locate project root dir
sys.path.insert(0, str(PROJECT_ROOT))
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
plt.rcParams.update({'font.size': 17})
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

#%% Gaussian fit for full region
import modules.statistics as statistics

mask_valid = counts > 0 # excludes bins with zero counts from error weighting

# Initial guess for A, mu, sigma:
fit_init = [10000, 3100, 10]

#coeff, var_matrix = curve_fit(statistics.gauss, xdata=bin_centres,
#                              ydata=counts, p0=fit_init)

coeff, var_matrix = curve_fit(statistics.gauss, xdata=bin_centres[mask_valid],
                              ydata=counts[mask_valid], p0=fit_init,
                              sigma = np.sqrt(counts[mask_valid]),
                              absolute_sigma=True)

errors = np.sqrt(np.diag(var_matrix)) # mu and sigma errors
mu_error = errors[1]
sigma_error = errors[2]

#%% Gaussian fit for signal region

# Define signal region
mask_signal = (bin_centres > 3070) & (bin_centres < 3122) # restrict range
mask_signal_valid = mask_signal & (counts > 0) # exclude bins with zero counts

# Initial guess for A, mu, sigma:
fit_init_signal = [10000, 3100, 10]

#coeff_signal, var_matrix_signal = curve_fit(statistics.gauss,
#                                            xdata=bin_centres[mask_signal],
#                                            ydata=counts[mask_signal],
#                                            p0=fit_init_signal)

coeff_signal, var_matrix_signal = curve_fit(statistics.gauss,
                                            xdata=bin_centres[mask_signal_valid],
                                            ydata=counts[mask_signal_valid],
                                            p0=fit_init_signal,
                                            sigma=np.sqrt(counts[mask_signal_valid]),
                                            absolute_sigma=True)

errors_signal = np.sqrt(np.diag(var_matrix_signal)) # mu and sigma errors
mu_error_signal = errors_signal[1]
sigma_error_signal = errors_signal[2]

#%% Plotting Gaussian fits
plt.rcParams.update({'font.size': 17})
hist_fit = statistics.gauss(bin_centres, *coeff) # full

#signal_fit = statistics.gauss(bin_centres[mask_signal], *coeff_signal) # signal
signal_fit_extrapolate = statistics.gauss(bin_centres, *coeff_signal) # extrapolating

plt.figure(figsize=(10, 6))

# Shaded signal region
plt.axvspan(3070, 3122, color="gray", alpha=0.15)

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, hist_fit, color="red", label="full fit") # full range

#plt.plot(bin_centres[mask_signal], signal_fit, color="green",
#         label="signal") # signal range

plt.plot(bin_centres, signal_fit_extrapolate, color="green",
         label="signal") # signal peak extrapolated over full range

plt.xlabel(r"$m_{J/\psi}$ [MeV/$c^2$]")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, rf"$m_{{J/\psi}} = {coeff[1]:.2f}({mu_error*100:.0f})$ MeV",
         color="red")
plt.text(2998, 38500, 
         rf"$m_{{J/\psi}} = {coeff_signal[1]:.2f}({mu_error_signal*100:.0f})$ MeV",
         color="green")

plt.xlim(2995, 3200)

#plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "Jpsi_mass_plt.svg",
#            format="svg", bbox_inches="tight") # save figure

plt.show()

#print("Fitted mean: " + str(coeff[1]))
#print("Fitted std: " + str(coeff[2])

#%% Composite plot also adding pulls
plt.rcParams.update({'font.size': 17})

# Set up a subplot with 2 rows, 1 column:
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10,7), sharex=True,
    gridspec_kw={'height_ratios':[0.7, 0.3]}
    )

# Shaded regions in background layer to data and fits
ax1.axvspan(3070, 3122, color="gray", alpha=0.15)
ax2.axvspan(3070, 3122, color="gray", alpha=0.15)

ax2.axhline(0, color='gray', ls='--')
ax2.axhspan(-3, 3, color="darkgray", alpha=0.15)

# Main histogram and Gaussian fits
ax1.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

ax1.plot(bin_centres, hist_fit, color="red", label="full fit") # full range

ax1.plot(bin_centres, signal_fit_extrapolate, color="green",
         label="signal") # signal peak extrapolated over full range

# Pull plot
y_fit_at_bins_red = statistics.gauss(bin_centres, *coeff)
pulls_red = ((counts[mask_valid] - y_fit_at_bins_red[mask_valid])
             / np.sqrt(counts[mask_valid]))

y_fit_at_bins_green = statistics.gauss(bin_centres, *coeff_signal)
pulls_green = ((counts[mask_signal_valid] - y_fit_at_bins_green[mask_signal_valid])
               / np.sqrt(counts[mask_signal_valid]))

#ax1 formatting
ax1.set_ylabel(r"Candidates per bin ($\times 10^3$)")
ax1.set_ylim(-1000, 45000)
ax1.legend()
ax1.yaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"{x/1000:.0f}")
    )

ax1.text(3001, 42000, rf"$m_{{J/\psi}} = {coeff[1]:.2f}({mu_error*100:.0f})$ MeV",
         color="red")
ax1.text(3001, 38500, 
         rf"$m_{{J/\psi}} = {coeff_signal[1]:.2f}({mu_error_signal*100:.0f})$ MeV",
         color="green")

ax1.set_yticks([5000, 15000, 25000, 35000], minor=True)

#ax2 formatting
ax2.scatter(bin_centres[mask_valid], pulls_red, s=2, color='red')
ax2.scatter(bin_centres[mask_signal_valid], pulls_green, s=2, color='green')

ax2.set_xlabel(r"$m_{J/\psi}$ (MeV)")
ax2.set_xticks([3000, 3050, 3100, 3150])
ax2.set_xticks([3025, 3075, 3125, 3175], minor=True)

ax2.set_ylabel(r"Pull ($\sigma$)")
ax2.set_yticks([-20, 0, 20])
ax2.set_yticks([-30, -10, 10, 30], minor=True)

# Overall formatting
fig.align_ylabels([ax1, ax2])

plt.xlim(2999.5, 3195)

fig.suptitle(r"$J/\psi$ inv. mass distribution")
fig.subplots_adjust(top=0.92, hspace=0.05)

# Save figure
plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "Jpsi_mass_Gauss.svg",
            format="svg", bbox_inches="tight") # save figure

#plt.tight_layout()
plt.show()