#%% Preamble

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FormatStrFormatter
from scipy.optimize import curve_fit
from scipy.special import erf

import modules.statistics as statistics
import modules.plots as plots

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

#%% Sideband exponential fits

# Define lower sideband mask:
mask_lowerSB = (bin_centres > 2997) & (bin_centres < 3050)
mask_lowerSB_valid = mask_lowerSB & (counts > 0)

fit_init_lowerSB = [1000, 0.02, 0]
x0_lowerSB = np.mean(bin_centres[mask_lowerSB]) # estimate shift x0

def exponential_lowerSB(x, y0, A, R0): # wrapper function to pass x0
    return statistics.exponential(x, x0_lowerSB, y0, A, R0)

coeff_lowerSB, var_matrix_lowerSB = curve_fit(exponential_lowerSB,
                                    xdata=bin_centres[mask_lowerSB_valid],
                                    ydata=counts[mask_lowerSB_valid],
                                    p0=fit_init_lowerSB,
                                    sigma = np.sqrt(counts[mask_lowerSB_valid]),
                                    absolute_sigma=True)

lower_fit = statistics.exponential(bin_centres, x0_lowerSB, *coeff_lowerSB)

# Define upper sideband mask:
mask_upperSB = (bin_centres > 3140) & (bin_centres < 3196)
mask_upperSB_valid = mask_upperSB & (counts > 0)

fit_init_upperSB = [260, 1000, -0.09]
x0_upperSB = np.mean(bin_centres[mask_upperSB]) # estimate shift x0

def exponential_upperSB(x, y0, A, R0):
    return statistics.exponential(x, x0_upperSB, y0, A, R0)

coeff_upperSB, var_matrix_upperSB = curve_fit(exponential_upperSB,
                                    xdata=bin_centres[mask_upperSB_valid],
                                    ydata=counts[mask_upperSB_valid],
                                    p0=fit_init_upperSB,
                                    sigma = np.sqrt(counts[mask_upperSB_valid]),
                                    absolute_sigma=True)

upper_fit = statistics.exponential(bin_centres, x0_upperSB, *coeff_upperSB)

#%% Composite plot also adding pulls
plt.rcParams.update({'font.size': 17})

# Set up a subplot with 2 rows, 1 column:
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10,7), sharex=True,
    gridspec_kw={'height_ratios':[0.7, 0.3]}
    )

# ax1 plotting
# Main histogram and Gaussian fits
ax1.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data",
             zorder=4)

ax1.plot(bin_centres, hist_fit, color="red", label="full Gauss", zorder=3) # full range

ax1.plot(bin_centres, signal_fit_extrapolate, color="green",
         label="signal Gauss", zorder=3) # signal peak extrapolated over full range

# Sideband exponential fits
ax1.plot(bin_centres[mask_lowerSB], lower_fit[mask_lowerSB], color="darkorange",
         label="SB exponential", zorder=5)

ax1.plot(bin_centres[mask_upperSB], upper_fit[mask_upperSB], color="darkorange",
         zorder=5)

# Pull plot
y_fit_at_bins_red = statistics.gauss(bin_centres, *coeff)
pulls_red = ((counts[mask_valid] - y_fit_at_bins_red[mask_valid])
             / np.sqrt(counts[mask_valid]))

y_fit_at_bins_green = statistics.gauss(bin_centres, *coeff_signal)
pulls_green = ((counts[mask_signal_valid] - y_fit_at_bins_green[mask_signal_valid])
               / np.sqrt(counts[mask_signal_valid]))

y_fit_at_lowerSB = statistics.exponential(bin_centres, x0_lowerSB, *coeff_lowerSB)
pulls_lowerSB = ((counts[mask_lowerSB_valid] - y_fit_at_lowerSB[mask_lowerSB_valid])
               / np.sqrt(counts[mask_lowerSB_valid]))

y_fit_at_upperSB = statistics.exponential(bin_centres, x0_upperSB, *coeff_upperSB)
pulls_upperSB = ((counts[mask_upperSB_valid] - y_fit_at_upperSB[mask_upperSB_valid])
               / np.sqrt(counts[mask_upperSB_valid]))

# ax2 plotting
ax2.scatter(bin_centres[mask_valid], pulls_red, s=2, color='red', zorder=5)
ax2.scatter(bin_centres[mask_signal_valid], pulls_green, s=2, color='green',
            zorder=5)
ax2.scatter(bin_centres[mask_lowerSB_valid], pulls_lowerSB, s=2, color='darkorange',
            zorder=5)
ax2.scatter(bin_centres[mask_upperSB_valid], pulls_upperSB, s=2, color='darkorange',
            zorder=5)

# ax1 formatting
ax1.set_ylabel(r"Candidates per bin ($\times 10^3$)")
ax1.set_ylim(-1000, 45000)

handles, labels = ax1.get_legend_handles_labels()
order = ['data', 'full Gauss', 'signal Gauss', 'SB exponential']
ax1.legend([handles[labels.index(label)] for label in order], order)

ax1.yaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"{x/1000:.0f}")
    )

ax1.text(3002, 42000, rf"$m_{{J/\psi}} = {coeff[1]:.2f}({mu_error*100:.0f})$ MeV",
         color="red")
ax1.text(3002, 38500, 
         rf"$m_{{J/\psi}} = {coeff_signal[1]:.2f}({mu_error_signal*100:.0f})$ MeV",
         color="green")

ax1.set_yticks([5000, 15000, 25000, 35000], minor=True)

# ax2 formatting

ax2.set_xlabel(r"$m_{J/\psi}$ (MeV)")
ax2.set_xticks([3000, 3050, 3100, 3150])
ax2.set_xticks([3025, 3075, 3125, 3175], minor=True)

ax2.set_ylabel(r"Pull ($\sigma$)")
ax2.set_yticks([-20, 0, 20])
ax2.set_yticks([-30, -10, 10, 30], minor=True)

# Overall formatting

# Signal shaded region
ax1.axvspan(3070, 3122, color="gray", alpha=0.15, zorder=1)
ax2.axvspan(3070, 3122, color="gray", alpha=0.15, zorder=1)

# Sideband shaded regions
ax1.axvspan(2997, 3050, color="gray", alpha=0.15, zorder=1)
ax2.axvspan(2997, 3050, color="gray", alpha=0.15, zorder=1)

ax1.axvspan(3140, 3196, color="gray", alpha=0.15, zorder=1)
ax2.axvspan(3140, 3196, color="gray", alpha=0.15, zorder=1)

# 3 sigma pull region
ax2.axhline(0, color='gray', ls='--', zorder=1)
ax2.axhspan(-3, 3, color="darkgray", alpha=0.15, zorder=1)
ax2.text(3002, 4, r"$\pm 3 \sigma$", color="darkgray")

fig.align_ylabels([ax1, ax2])

plt.xlim(2996.5, 3198)

fig.suptitle(r"$J/\psi$ inv. mass distribution")
fig.subplots_adjust(top=0.92, hspace=0.05)

# Save figure
plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "Jpsi_mass_Gauss.svg",
            format="svg", bbox_inches="tight") # save figure

#plt.tight_layout()
plt.show()

#%% Crystal Ball function
# masks: mask_signal and mask_signal_valid- fitting to signal only

# Initial guess for *p:
H_init = np.sum(counts[mask_signal_valid])
CB_init = [H_init, 1, 3, 3100, 10] # [H, alpha, n, mu, sigma]

# Constrain parameter bounds
CB_constrain = ([0, 0.01, 1.01, 0, 0], # key: alpha > 0.01, n > 1.01
                [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])

#coeff, var_matrix = curve_fit(statistics.gauss, xdata=bin_centres,
#                              ydata=counts, p0=fit_init)

CB_coeff, CB_var_matrix = curve_fit(statistics.CrystalBall,
                                    xdata=bin_centres[mask_signal_valid],
                                    ydata=counts[mask_signal_valid],
                                    p0=CB_init,
                                    sigma = np.sqrt(counts[mask_signal_valid]),
                                    absolute_sigma=True)

CB_errors = np.sqrt(np.diag(CB_var_matrix)) # mu and sigma errors
CB_mu_error = CB_errors[3]
CB_sigma_error = CB_errors[4]

#%% Plot CB + Gaussian fits

CB_signal_fit_extrapolate = statistics.CrystalBall(bin_centres, *CB_coeff) # extrapolating

plt.figure(figsize=(10, 6))

# Shaded signal region
plt.axvspan(3070, 3122, color="gray", alpha=0.15)

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, CB_signal_fit_extrapolate,
         color="royalblue", label="signal CB", lw=2)

plt.plot(bin_centres, signal_fit_extrapolate, color="green",
         label="signal Gauss", lw=2) # signal peak extrapolated over full range

plt.xlabel(r"$m_{J/\psi}$ [MeV/$c^2$]")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, 
         rf"$m_{{J/\psi}} = {coeff_signal[1]:.2f}({mu_error_signal*100:.0f})$ MeV",
         color="green")

plt.text(2998, 38500, rf"$m_{{J/\psi}} = {CB_coeff[3]:.2f}({CB_mu_error*100:.0f})$ MeV",
         color="royalblue")

plt.xlim(2995, 3200)

#plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "Jpsi_mass_plt.svg",
#            format="svg", bbox_inches="tight") # save figure

plt.show()

#%% Composite plot also adding pulls- Gaussian, CrystalBall fits

# Set up a subplot with 2 rows, 1 column:
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10,7), sharex=True,
    gridspec_kw={'height_ratios':[0.7, 0.3]}
    )

# ax1 plotting
# Gaussian and CrystalBall fits
ax1.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data",
             zorder=4)

ax1.plot(bin_centres, signal_fit_extrapolate, color="green",
         label="signal Gauss", zorder=3, lw=2)

ax1.plot(bin_centres, CB_signal_fit_extrapolate, color="royalblue",
         label="signal CB", zorder=3, lw=2)


# Pull plot

y_fit_at_bins_green = statistics.gauss(bin_centres, *coeff_signal)
pulls_green = ((counts[mask_valid] - y_fit_at_bins_green[mask_valid])
               / np.sqrt(counts[mask_valid]))

y_fit_at_bins_blue = statistics.CrystalBall(bin_centres, *CB_coeff)
pulls_blue = ((counts[mask_valid] - y_fit_at_bins_blue[mask_valid])
               / np.sqrt(counts[mask_valid]))

# ax2 plotting
ax2.scatter(bin_centres[mask_valid], pulls_green, s=2, color='green',
            zorder=5)

ax2.scatter(bin_centres[mask_valid], pulls_blue, s=2, color='royalblue',
            zorder=5)

# ax1 formatting
ax1.set_ylabel(r"Candidates per bin ($\times 10^3$)")
ax1.set_ylim(-1000, 45000)

handles, labels = ax1.get_legend_handles_labels()
order = ['data', 'signal Gauss', 'signal CB']
ax1.legend([handles[labels.index(label)] for label in order], order)

ax1.yaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"{x/1000:.0f}")
    )

ax1.text(3002, 42000, 
         rf"$m_{{J/\psi}} = {coeff_signal[1]:.2f}({mu_error_signal*100:.0f})$ MeV",
         color="green")
ax1.text(3002, 38500,
         rf"$m_{{J/\psi}} = {CB_coeff[3]:.2f}({CB_mu_error*100:.0f})$ MeV",
         color="royalblue")

ax1.set_yticks([5000, 15000, 25000, 35000], minor=True)

# ax2 formatting

ax2.set_xlabel(r"$m_{J/\psi}$ (MeV)")
ax2.set_xticks([3000, 3050, 3100, 3150])
ax2.set_xticks([3025, 3075, 3125, 3175], minor=True)

ax2.set_ylabel(r"Pull ($\sigma$)")
ax2.set_yticks([-20, 0, 20])
ax2.set_yticks([-30, -10, 10, 30], minor=True)

# Overall formatting

# Signal shaded region
ax1.axvspan(3070, 3122, color="gray", alpha=0.15, zorder=1)
ax2.axvspan(3070, 3122, color="gray", alpha=0.15, zorder=1)

# 3 sigma pull region
ax2.axhline(0, color='gray', ls='--', zorder=1)
ax2.axhspan(-3, 3, color="darkgray", alpha=0.15, zorder=1)
ax2.text(3002, 4, r"$\pm 3 \sigma$", color="darkgray")

fig.align_ylabels([ax1, ax2])

plt.xlim(2996.5, 3198)

fig.suptitle(r"$J/\psi$ inv. mass distribution")
fig.subplots_adjust(top=0.92, hspace=0.05)

# Save figure
plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "Jpsi_mass_CrystalBall.svg",
            format="svg", bbox_inches="tight") # save figure

#plt.tight_layout()
plt.show()

#%% Return CrystalBall fitted parameters
print("CB coefficients:", CB_coeff)
print("CB uncertainties:", CB_errors)

#%% Plot

save_plot = PROJECT_ROOT / "figures" / "measurement_comparisons" / "Gauss_CB.svg"

plot_path = PROJECT_ROOT / "figures"
plots.measurement_comparison(
    data=[coeff[1], coeff_signal[1], CB_coeff[3]],
    data_errors=[mu_error, mu_error_signal, CB_mu_error],
    labels=['full Gauss', 'signal Gauss', 'signal CB'],
    expected=3096.900,
    expected_error=0.006,
    expected_label='PDG 2026',
    x_label=r'$m_{J/\psi}$ (MeV)',
    y_label='',
    values=True,
    major_ticks = np.arange(3096.7, 3097.3, 0.2),
    minor_ticks = 1,
    save_plot = save_plot
)