#%% Preamble

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FormatStrFormatter
from scipy.optimize import curve_fit
from scipy.special import erf

import sys
from pathlib import Path

# Directories (see project_structure.txt)
PROJECT_ROOT = Path(__file__).resolve().parent.parent # locate project root dir
sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR = PROJECT_ROOT / "data" # locate data folder
FIGURE_DIR = PROJECT_ROOT / "figures" / "Jpsi_inv_mass" # locate figures folder

import modules.statistics as statistics
import modules.plots as plots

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

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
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

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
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
#plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "Jpsi_mass_Gauss.svg",
#            format="svg", bbox_inches="tight") # save figure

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

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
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
#plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "Jpsi_mass_CrystalBall.svg",
#            format="svg", bbox_inches="tight") # save figure

#plt.tight_layout()
plt.show()

#%% Return CrystalBall fitted parameters
print("CB coefficients:", CB_coeff)
print("CB uncertainties:", CB_errors)

#%% Measurement comparison

save_plot = PROJECT_ROOT / "figures" / "measurement_comparisons" / "Gauss_CB.svg"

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
    save_plot = None,
    label_position=0.98
)

#%% Gauss + linear

# Fitting:

# mask_valid: constrains to counts > 0

x0 = 3100
A_init_GL = 1000
mu_init_GL = 3100
sigma_init_GL = 10
a0_init_GL= 1000
a1_init_GL = 10

init_GL = [A_init_GL, mu_init_GL, sigma_init_GL,
           a0_init_GL, a1_init_GL] # A, mu, sigma, a0, a1 = p

def GL(x, *p):
    return statistics.gauss_linear(x, x0, *p)
    

coeff_GL, var_matrix_GL = curve_fit(GL,
                                    xdata=bin_centres[mask_valid],
                                    ydata=counts[mask_valid],
                                    p0=init_GL,
                                    sigma=np.sqrt(counts[mask_valid]),
                                    absolute_sigma=True)

errors_GL = np.sqrt(np.diag(var_matrix_GL))
mu_error_GL = errors_GL[1]
sigma_error_GL = errors_GL[2]

fit_GL = GL(bin_centres, *coeff_GL)

A_GL, mu_GL, sigma_GL, a0_GL, a1_GL = coeff_GL

GL_G_only = statistics.gauss(bin_centres, A_GL, mu_GL, sigma_GL)
GL_L_only = statistics.linear(bin_centres, x0, a0_GL, a1_GL)

# Reduced chi-squared:
chi2_GL = np.sum((counts[mask_valid] - fit_GL[mask_valid])**2 / counts[mask_valid])
dof_GL = len(counts[mask_valid]) - len(coeff_GL)
reduced_chi2_GL = chi2_GL / dof_GL

# Plotting:

plt.figure(figsize=(10, 6))

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, fit_GL, color="red", label="Gauss + linear", lw=2)

# Individual components:
plt.plot(bin_centres, GL_G_only, color="orange", label="Gauss", lw=2,  ls='--')
plt.plot(bin_centres, GL_L_only, color="palegreen", label="linear", lw=2, ls='--')

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, 
         rf"$m_{{J/\psi}} = {mu_GL:.2f}({mu_error_GL*100:.0f})$ MeV",
         color="red")
plt.text(2998, 38500,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_GL:.2f}", color="black")

plt.xlim(2995, 3200)

plt.show()

#%% Gauss + quadratic

# Fitting:

x0 = 3100
A_init_GQ = 1000
mu_init_GQ = 3100
sigma_init_GQ = 10
a0_init_GQ= 1000
a1_init_GQ = 10
a2_init_GQ = 10

init_GQ = [A_init_GQ, mu_init_GQ, sigma_init_GQ,
           a0_init_GQ, a1_init_GQ, a2_init_GQ] # initial *p

def GQ(x, *p):
    return statistics.gauss_quadratic(x, x0, *p)
    

coeff_GQ, var_matrix_GQ = curve_fit(GQ,
                                    xdata=bin_centres[mask_valid],
                                    ydata=counts[mask_valid],
                                    p0=init_GQ,
                                    sigma=np.sqrt(counts[mask_valid]),
                                    absolute_sigma=True)

errors_GQ = np.sqrt(np.diag(var_matrix_GQ))
mu_error_GQ = errors_GQ[1]
sigma_error_GQ = errors_GQ[2]

fit_GQ = GQ(bin_centres, *coeff_GQ)

A_GQ, mu_GQ, sigma_GQ, a0_GQ, a1_GQ, a2_GQ = coeff_GQ # fitted *p

GQ_G_only = statistics.gauss(bin_centres, A_GQ, mu_GQ, sigma_GQ)
GQ_Q_only = statistics.quadratic(bin_centres, x0, a0_GQ, a1_GQ, a2_GQ)

# Reduced chi-squared:
chi2_GQ = np.sum((counts[mask_valid] - fit_GQ[mask_valid])**2 / counts[mask_valid])
dof_GQ = len(counts[mask_valid]) - len(coeff_GQ)
reduced_chi2_GQ = chi2_GQ / dof_GQ

# Plotting:

plt.figure(figsize=(10, 6))

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, fit_GQ, color="red", label="Gauss + quad", lw=2)

# Individual components:
plt.plot(bin_centres, GQ_G_only, color="orange", label="Gauss", lw=2,  ls='--')
plt.plot(bin_centres, GQ_Q_only, color="palegreen", label="quad", lw=2, ls='--')

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, 
         rf"$m_{{J/\psi}} = {mu_GQ:.2f}({mu_error_GQ*100:.0f})$ MeV",
         color="red")
plt.text(2998, 38500,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_GQ:.2f}", color="black")

plt.xlim(2995, 3200)

plt.show()

#%% Gauss + exponential

# Fitting:

x0 = 3100
A_init_GE = 1000
mu_init_GE = 3100
sigma_init_GE = 10
a0_init_GE= 1000
A_B_init_GE = 10
R0_init_GE = 0.01

init_GE = [A_init_GE, mu_init_GE, sigma_init_GE,
           a0_init_GE, A_B_init_GE, R0_init_GE]

def GE(x, *p):
    return statistics.gauss_exponential(x, x0, *p)
    

coeff_GE, var_matrix_GE = curve_fit(GE,
                                    xdata=bin_centres[mask_valid],
                                    ydata=counts[mask_valid],
                                    p0=init_GE,
                                    sigma=np.sqrt(counts[mask_valid]),
                                    absolute_sigma=True)

errors_GE = np.sqrt(np.diag(var_matrix_GE))
mu_error_GE = errors_GE[1]
sigma_error_GE = errors_GE[2]

fit_GE = GE(bin_centres, *coeff_GE)

A_GE, mu_GE, sigma_GE, a0_GE, A_B_GE, R0_GE = coeff_GE

GE_G_only = statistics.gauss(bin_centres, A_GE, mu_GE, sigma_GE)
GE_E_only = statistics.exponential(bin_centres, x0, a0_GE, A_B_GE, R0_GE)

# Reduced chi-squared:
chi2_GE = np.sum((counts[mask_valid] - fit_GE[mask_valid])**2 / counts[mask_valid])
dof_GE = len(counts[mask_valid]) - len(coeff_GE)
reduced_chi2_GE = chi2_GE / dof_GE

# Plotting:

plt.figure(figsize=(10, 6))

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, fit_GE, color="red", label="Gauss + exp", lw=2)

# Individual components:
plt.plot(bin_centres, GE_G_only, color="orange", label="Gauss", lw=2,  ls='--')
plt.plot(bin_centres, GE_E_only, color="palegreen", label="exp", lw=2, ls='--')

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, 
         rf"$m_{{J/\psi}} = {mu_GE:.2f}({mu_error_GE*100:.0f})$ MeV",
         color="red")
plt.text(2998, 38500,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_GE:.2f}", color="black")

plt.xlim(2995, 3200)

plt.show()

#%% Crystal Ball + linear

# Fitting:

x0 = 3100
H_init_CBL = np.sum(counts[mask_signal_valid])
alpha_init_CBL = 1
n_init_CBL = 3
mu_init_CBL = 3100
sigma_init_CBL = 10
a0_init_CBL= 1000
a1_init_CBL = 10

CBL_constrain = ([0, 0.01, 1.01, 0, 0, 0, -np.inf],
                 [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])

init_CBL = [H_init_CBL, alpha_init_CBL, n_init_CBL,
            mu_init_CBL, sigma_init_CBL,
           a0_init_CBL, a1_init_CBL]

def CBL(x, *p):
    return statistics.crystal_linear(x, x0, *p)
    

coeff_CBL, var_matrix_CBL = curve_fit(CBL,
                                    xdata=bin_centres[mask_valid],
                                    ydata=counts[mask_valid],
                                    p0=init_CBL,
                                    sigma=np.sqrt(counts[mask_valid]),
                                    absolute_sigma=True)

errors_CBL = np.sqrt(np.diag(var_matrix_CBL))
mu_error_CBL = errors_CBL[3]
sigma_error_CBL = errors_CBL[4]

fit_CBL = CBL(bin_centres, *coeff_CBL)

H_CBL, alpha_CBL, n_CBL, mu_CBL, sigma_CBL, a0_CBL, a1_CBL = coeff_CBL

CBL_CB_only = statistics.CrystalBall(bin_centres, H_CBL, alpha_CBL, n_CBL,
                                 mu_CBL, sigma_CBL)
CBL_L_only = statistics.linear(bin_centres, x0, a0_CBL, a1_CBL)

# Reduced chi-squared:
chi2_CBL = np.sum((counts[mask_valid] - fit_CBL[mask_valid])**2 / counts[mask_valid])
dof_CBL = len(counts[mask_valid]) - len(coeff_CBL)
reduced_chi2_CBL = chi2_CBL / dof_CBL

# Plotting:

plt.figure(figsize=(10, 6))

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, fit_CBL, color="red", label="Crystal Ball + linear", lw=2)

# Individual components:
plt.plot(bin_centres, CBL_CB_only, color="orange", label="Crystal Ball",
         lw=2,  ls='--')
plt.plot(bin_centres, CBL_L_only, color="palegreen", label="linear",
         lw=2, ls='--')

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, 
         rf"$m_{{J/\psi}} = {mu_CBL:.2f}({mu_error_CBL*100:.0f})$ MeV",
         color="red")
plt.text(2998, 38500,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_CBL:.2f}", color="black")

plt.xlim(2995, 3200)

plt.show()

#%% Crystal Ball + quadratic

# Fitting:

x0 = 3100
H_init_CBQ = np.sum(counts[mask_signal_valid])
alpha_init_CBQ = 1
n_init_CBQ = 3
mu_init_CBQ = 3100
sigma_init_CBQ = 10
a0_init_CBQ= 1000
a1_init_CBQ = 10
a2_init_CBQ = 10

CBQ_constrain = ([0, 0.01, 1.01, 0, 0, 0, -np.inf, -np.inf],
                 [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])

init_CBQ = [H_init_CBQ, alpha_init_CBQ, n_init_CBQ,
            mu_init_CBQ, sigma_init_CBQ,
           a0_init_CBQ, a1_init_CBQ, a2_init_CBQ]

def CBQ(x, *p):
    return statistics.crystal_quadratic(x, x0, *p)
    

coeff_CBQ, var_matrix_CBQ = curve_fit(CBQ,
                                    xdata=bin_centres[mask_valid],
                                    ydata=counts[mask_valid],
                                    p0=init_CBQ,
                                    sigma=np.sqrt(counts[mask_valid]),
                                    absolute_sigma=True)

errors_CBQ = np.sqrt(np.diag(var_matrix_CBQ))
mu_error_CBQ = errors_CBQ[3]
sigma_error_CBQ = errors_CBQ[4]

fit_CBQ = CBQ(bin_centres, *coeff_CBQ)

H_CBQ, alpha_CBQ, n_CBQ, mu_CBQ, sigma_CBQ, a0_CBQ, a1_CBQ, a2_CBQ = coeff_CBQ

CBQ_CB_only = statistics.CrystalBall(bin_centres, H_CBQ, alpha_CBQ, n_CBQ,
                                 mu_CBQ, sigma_CBQ)
CBQ_Q_only = statistics.quadratic(bin_centres, x0, a0_CBQ, a1_CBQ, a2_CBQ)

# Reduced chi-squared:
chi2_CBQ = np.sum((counts[mask_valid] - fit_CBQ[mask_valid])**2 / counts[mask_valid])
dof_CBQ = len(counts[mask_valid]) - len(coeff_CBQ)
reduced_chi2_CBQ = chi2_CBQ / dof_CBQ

# Plotting:

plt.figure(figsize=(10, 6))

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, fit_CBQ, color="red", label="Crystal Ball + quad", lw=2)

# Individual components:
plt.plot(bin_centres, CBQ_CB_only, color="orange", label="Crystal Ball", lw=2,  ls='--')
plt.plot(bin_centres, CBQ_Q_only, color="palegreen", label="quad", lw=2, ls='--')

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, 
         rf"$m_{{J/\psi}} = {mu_CBQ:.2f}({mu_error_CBQ*100:.0f})$ MeV",
         color="red")
plt.text(2998, 38500,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_CBQ:.2f}", color="black")

plt.xlim(2995, 3200)

plt.show()

#%% Crystal Ball + exponential

# Fitting:

x0 = 3100
H_init_CBE = np.sum(counts[mask_signal_valid])
alpha_init_CBE = 1
n_init_CBE = 3
mu_init_CBE = 3100
sigma_init_CBE = 10
a0_init_CBE= 1000
A_B_init_CBE = 0.02
R0_init_CBE = 0

CBE_constrain = ([0, 0.01, 1.01, 0, 0, 0, -np.inf, -50],
                 [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, 50])

init_CBE = [H_init_CBE, alpha_init_CBE, n_init_CBE,
            mu_init_CBE, sigma_init_CBE,
           a0_init_CBE, A_B_init_CBE, R0_init_CBE]

def CBE(x, *p):
    return statistics.crystal_exponential(x, x0, *p)
    

coeff_CBE, var_matrix_CBE = curve_fit(CBE,
                                    xdata=bin_centres[mask_valid],
                                    ydata=counts[mask_valid],
                                    p0=init_CBE,
                                    sigma=np.sqrt(counts[mask_valid]),
                                    absolute_sigma=True)

errors_CBE = np.sqrt(np.diag(var_matrix_CBE))
mu_error_CBE = errors_CBE[3]
sigma_error_CBE = errors_CBE[4]

fit_CBE = CBE(bin_centres, *coeff_CBE)

H_CBE, alpha_CBE, n_CBE, mu_CBE, sigma_CBE, a0_CBE, A_B_CBE, R0_CBE = coeff_CBE

CBE_CB_only = statistics.CrystalBall(bin_centres, H_CBE, alpha_CBE, n_CBE,
                                 mu_CBE, sigma_CBE)
CBE_E_only = statistics.exponential(bin_centres, x0, a0_CBE, A_B_CBE, R0_CBE)

# Reduced chi-squared:
chi2_CBE = np.sum((counts[mask_valid] - fit_CBE[mask_valid])**2 / counts[mask_valid])
dof_CBE = len(counts[mask_valid]) - len(coeff_CBE)
reduced_chi2_CBE = chi2_CBE / dof_CBE

# Plotting:

plt.figure(figsize=(10, 6))

plt.errorbar(x=bin_centres, y=counts,
             yerr=np.sqrt(counts), xerr=1.25/2,
             fmt="o", markersize=2, capsize=2, color="black", label="data")

plt.plot(bin_centres, fit_CBE, color="red", label="Crystal Ball + exp", lw=2)

# Individual components:
plt.plot(bin_centres, CBE_CB_only, color="orange", label="Crystal Ball",
         lw=2,  ls='--')
plt.plot(bin_centres, CBE_E_only, color="palegreen", label="exp",
         lw=2, ls='--')

plt.xlabel(r"$m_{J/\psi}$ (MeV)")
plt.ylabel("Candidates per bin")
plt.title(r"$J/\psi$ inv. mass distribution")
plt.legend()

plt.text(2998, 42000, 
         rf"$m_{{J/\psi}} = {mu_CBE:.2f}({mu_error_CBE*100:.0f})$ MeV",
         color="red")
plt.text(2998, 38500,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_CBE:.2f}", color="black")

plt.xlim(2995, 3200)

plt.show()

#%% S+B plot

# Create gridspec env

fig = plt.figure(figsize=(18, 12))

gs = fig.add_gridspec(
    3, 3,
    height_ratios=[1, 1, 0.86],  # residual takes ~30% of total height
    hspace=0.35,
    wspace=0.3
)

ax1 = fig.add_subplot(gs[0, 0]) # GL
ax2 = fig.add_subplot(gs[0, 1]) # GQ
ax3 = fig.add_subplot(gs[0, 2]) # GE

ax4 = fig.add_subplot(gs[1, 0]) # CBL
ax5 = fig.add_subplot(gs[1, 1]) # CBQ
ax6 = fig.add_subplot(gs[1, 2]) # CBE

ax_pull = fig.add_subplot(gs[2, :]) # pulls (full width)

# ax1 (GL)

ax1.plot(bin_centres, fit_GL, color="red", label="S+B", lw=2)

ax1.plot(bin_centres, GL_G_only, color="orange", label="S", lw=2,  ls='--')
ax1.plot(bin_centres, GL_L_only, color="palegreen", label="B", lw=2, ls='--')

ax1.set_title("Gaussian + linear")

ax1.text(2998, 40000,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_GL:.2f}", color="black")

# ax2 (GQ)

ax2.plot(bin_centres, fit_GQ, color="red", label="S+B", lw=2)

ax2.plot(bin_centres, GQ_G_only, color="orange", label="S", lw=2,  ls='--')
ax2.plot(bin_centres, GQ_Q_only, color="palegreen", label="B", lw=2, ls='--')

ax2.set_title("Gaussian + quadratic")

ax2.text(2998, 40000,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_GQ:.2f}", color="black")

# ax3 (GE)

ax3.plot(bin_centres, fit_GE, color="red", label="S+B", lw=2)

ax3.plot(bin_centres, GE_G_only, color="orange", label="S", lw=2,  ls='--')
ax3.plot(bin_centres, GE_E_only, color="palegreen", label="B", lw=2, ls='--')

ax3.set_title("Gaussian + exponential")

ax3.text(2998, 40000,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_GE:.2f}", color="black")

# ax4 (CBL)

ax4.plot(bin_centres, fit_CBL, color="red", label="S+B", lw=2)

ax4.plot(bin_centres, CBL_CB_only, color="orange", label="S", lw=2,  ls='--')
ax4.plot(bin_centres, CBL_L_only, color="palegreen", label="B", lw=2, ls='--')

ax4.set_title("Crystal Ball + linear")

ax4.text(2998, 40000,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_CBL:.2f}", color="black")

# ax5 (CBQ)

ax5.plot(bin_centres, fit_CBQ, color="red", label="S+B", lw=2)

ax5.plot(bin_centres, CBQ_CB_only, color="orange", label="S", lw=2,  ls='--')
ax5.plot(bin_centres, CBQ_Q_only, color="palegreen", label="B", lw=2, ls='--')

ax5.set_title("Crystal Ball + quadratic")

ax5.text(2998, 40000,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_CBQ:.2f}", color="black")

# ax6 (CBE)

ax6.plot(bin_centres, fit_CBE, color="red", label="S+B", lw=2)

ax6.plot(bin_centres, CBE_CB_only, color="orange", label="S", lw=2,  ls='--')
ax6.plot(bin_centres, CBE_E_only, color="palegreen", label="B", lw=2, ls='--')

ax6.set_title("Crystal Ball + exponential")

ax6.text(2998, 40000,
         rf"$\chi_{{\nu}}^2$ = {reduced_chi2_CBE:.2f}", color="black")


for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
    
    ax.errorbar(x=bin_centres, y=counts,
                yerr=np.sqrt(counts), xerr=1.25/2,
                fmt="o", markersize=2, capsize=2, color="black", label="data")
    
    ax.set_xlim(2995, 3200)
    ax.set_ylim(-1000, 45000)
    
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"{x/1000:.0f}")
        )

    ax.set_yticks([0, 20000, 40000])
    ax.set_yticks([10000, 30000], minor=True)

    ax.set_xticks([3000, 3100, 3200])
    ax.set_xticks([3050, 3150], minor=True)

# Legend
handles, labels = ax1.get_legend_handles_labels()
order = ["data", "S+B", "S", "B"]
ax1.legend([handles[labels.index(label)] for label in order], order, fontsize=14)

# Remove y-axis tick labels from middle and right columns
for ax in [ax2, ax3, ax5, ax6]:
    ax.tick_params(labelleft=False)

# Remove x-axis tick labels from top row
for ax in [ax1, ax2, ax3]:
    ax.tick_params(labelbottom=False)

fig.supxlabel(r"$m_{J/\psi}$ (MeV)")
ax4.set_ylabel(r"Candidates per bin ($\times 10^3$)")

# ax_pull (pulls)

fits = [fit_GL, fit_GQ, fit_GE, fit_CBL, fit_CBQ, fit_CBE]
pulls = []

for fit in fits:
    pull = (counts[mask_valid] - fit[mask_valid]) / np.sqrt(counts[mask_valid])
    pulls.append(pull)

labels = ["G + L", "G + Q", "G + E",
          "CB + L", "CB + Q", "CB + E"]
shapes = ['o', 'o', 'o', 's', 's', 's']

for pull, label, shape in zip(pulls, labels, shapes):
    ax_pull.scatter(bin_centres[mask_valid], pull, label=label,
                    s=6, marker=shape, zorder=3)

ax_pull.set_xlim(2995, 3200)
ax_pull.set_ylim(-18, 19)

ax_pull.set_xticks([3000, 3050, 3100, 3150, 3200])
ax_pull.set_xticks([3025, 3075, 3125, 3175], minor=True)
ax_pull.set_ylabel(r"Pull ($\sigma$)")
ax_pull.set_yticks([-10, 0, 10])
ax_pull.set_yticks([-15, -5, 0, 5, 15], minor=True)

ax_pull.axhspan(-3, 3, color="darkgray", alpha=0.3, zorder=1)
ax_pull.axhline(0, color="darkgray", ls="--", lw=1, zorder=1)


ax_pull.legend(loc="upper left", ncol=2, fontsize=12, frameon=True)

ax5.yaxis.set_label_coords(-0.12, 0.5)
ax_pull.yaxis.set_label_coords(-0.032, 0.5)

#plt.savefig(PROJECT_ROOT / "figures" / "Jpsi_inv_mass" / "S+B_fits.svg",
#            format="svg", bbox_inches="tight") # save figure

plt.show()

#%% S+B mass comparison

save_plot = PROJECT_ROOT / "figures" / "measurement_comparisons" / "S+B_mass.svg"

mu_values_SB = [mu_GL, mu_GQ, mu_GE, mu_CBL, mu_CBQ, mu_CBE]

mu_errors_SB = [mu_error_GL, mu_error_GQ, mu_error_GE, mu_error_CBL,
                mu_error_CBQ, mu_error_CBE]

plots.measurement_comparison(
    data=mu_values_SB,
    data_errors=mu_errors_SB,
    labels=['G+L', 'G+Q', 'G+E', 'CB+L', 'CB+Q', 'CB+E'],
    expected=3096.900,
    expected_error=0.006,
    expected_label='PDG 2026',
    x_label=r'$m_{J/\psi}$ (MeV)',
    y_label='',
    values=False,
    major_ticks = [3096.75, 3096.9, 3097.15],
    minor_ticks = 1,
    save_plot = None,
    label_position=0.98
)

#%% S+B width comparison

save_plot = PROJECT_ROOT / "figures" / "measurement_comparisons" / "S+B_width.svg"

sigma_values_SB = [sigma_GL, sigma_GQ, sigma_GE, sigma_CBL, sigma_CBQ, sigma_CBE]

sigma_errors_SB = [sigma_error_GL, sigma_error_GQ, sigma_error_GE, sigma_error_CBL,
                sigma_error_CBQ, sigma_error_CBE]

plots.measurement_comparison(
    data=sigma_values_SB,
    data_errors=sigma_errors_SB,
    labels=['G+L', 'G+Q', 'G+E', 'CB+L', 'CB+Q', 'CB+E'],
    expected=None,
    expected_error=None,
    expected_label=None,
    x_label=r'$\Delta m_{J/\psi}$ (MeV)',
    y_label='',
    values=True,
    major_ticks = [13.5, 14.0, 14.5],
    minor_ticks = 1,
    save_plot = None,
    label_position=0.98
)