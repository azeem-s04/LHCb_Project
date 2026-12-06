#%% Preamble

# Import modules

import uproot
#import awkward as ak
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Access data using settings specified in config.py
from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

# Add project root to Python's module search path
sys.path.insert(0, str(PROJECT_ROOT))

import config

# Checks:
print("Config imported from:", config.__file__)
print("SAMPLE_DIR available:", hasattr(config, "SAMPLE_DIR"))

from config import SAMPLE_DIR

print("Sample directory:", SAMPLE_DIR)

root_files = sorted(SAMPLE_DIR.glob("*.root"))

print(f"Number of ROOT files: {len(root_files)}")

for file in root_files:
    print(file.name)

# Define variables

root_file = uproot.open(root_files[0]) # "00334560_00000001_1.dvntuple.root"
DecayTree = root_file["Btree/DecayTree"] # values
DecayBranches = DecayTree.keys() # keys

#%% J/psi to dimuon array

# Initialise empty array
Jpsi_dimuon_entries_length = 11
Jpsi_dimuon_correlations = np.empty(Jpsi_dimuon_entries_length, dtype=object)

# Storing variables in array
Jpsi_dimuon_correlations[0] = DecayTree["J_psi_1S_ENDVERTEX_CHI2"].array()
Jpsi_dimuon_correlations[1] = DecayTree["J_psi_1S_PT"].array()
Jpsi_dimuon_correlations[2] = DecayTree["J_psi_1S_IPCHI2_OWNPV"].array()
Jpsi_dimuon_correlations[3] = DecayTree["J_psi_1S_DIRA_OWNPV"].array()
Jpsi_dimuon_correlations[4] = DecayTree["muplus_PT"].array()
Jpsi_dimuon_correlations[5] = DecayTree["muminus_PT"].array()

abs_muplus_P_muminus_P = np.abs(DecayTree["muplus_PT"].array()) 
+ np.abs(DecayTree["muminus_PT"].array())
Jpsi_dimuon_correlations[6] = abs_muplus_P_muminus_P

Jpsi_dimuon_correlations[7] = DecayTree["muplus_IPCHI2_OWNPV"].array()
Jpsi_dimuon_correlations[8] = DecayTree["muminus_IPCHI2_OWNPV"].array()



muplus_v2 = DecayTree["muplus_MC12TuneV2_ProbNNmu"].array()
muplus_v3 = DecayTree["muplus_MC12TuneV3_ProbNNmu"].array()
muplus_v4 = DecayTree["muplus_MC12TuneV4_ProbNNmu"].array()
muplus_v5 = DecayTree["muplus_MC15TuneV1_ProbNNmu"].array()
prob_NN_muplus = np.empty(len(muplus_v2))

for i in range(len(muplus_v2)):
    prob_NN_muplus[i] = np.mean([
        muplus_v2[i],
        muplus_v3[i],
        muplus_v4[i],
        muplus_v5[i]
    ])

Jpsi_dimuon_correlations[9] = prob_NN_muplus



muminus_v2 = DecayTree["muminus_MC12TuneV2_ProbNNmu"].array()
muminus_v3 = DecayTree["muminus_MC12TuneV3_ProbNNmu"].array()
muminus_v4 = DecayTree["muminus_MC12TuneV4_ProbNNmu"].array()
muminus_v5 = DecayTree["muminus_MC15TuneV1_ProbNNmu"].array()

prob_NN_muminus = np.empty(len(muminus_v2))

for i in range(len(muminus_v2)):
    prob_NN_muminus[i] = np.mean([
        muminus_v2[i],
        muminus_v3[i],
        muminus_v4[i],
        muminus_v5[i]
    ])

Jpsi_dimuon_correlations[10] = prob_NN_muminus

#%% Correlation matrix
from scipy import stats

# Calculating Pearson correlation coefficient and storing in a matrix of coefficients:
    
Jpsi_dimuon_matrix = np.empty([Jpsi_dimuon_entries_length, Jpsi_dimuon_entries_length])

for i in range(Jpsi_dimuon_entries_length):
    for j in range(Jpsi_dimuon_entries_length):
        Jpsi_dimuon_matrix[i, j] = stats.pearsonr(Jpsi_dimuon_correlations[i],
                                              Jpsi_dimuon_correlations[j]).statistic

#%% Plot heatmap
axes_keys = ["J_psi_1S_ENDVERTEX_CHI2", "J_psi_1S_PT", "J_psi_1S_IPCHI2_OWNPV",
             "J_psi_1S_DIRA_OWNPV", "muplus_PT", "muminus_PT", "abs_muplus_P_muminus_P",
             "muplus_IPCHI2_OWNPV", "muminus_IPCHI2_OWNPV", "prob_NN_muplus",
             "prob_NN_muminus"]

plt.rcParams["font.family"] = "Times New Roman"

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(np.round(Jpsi_dimuon_matrix, 2))
ax.set_xticks(range(len(axes_keys)), labels=axes_keys, rotation=45,
              rotation_mode="xtick", fontsize=17)
ax.set_yticks(range(len(axes_keys)), labels=axes_keys, rotation=45,
              rotation_mode="ytick", fontsize=17)

for i in range(len(axes_keys)):
    for j in range(len(axes_keys)):
        text = ax.text(j, i, f"{Jpsi_dimuon_matrix[i, j]:.2f}",
                       ha="center", va="center", color="w", fontsize=17)

ax.set_title(r"$J/\psi \to \mu^+ \mu^-$ correlations", fontsize=17)
fig.tight_layout()
plt.show()

#%% Save figure
fig.savefig("figures/correlations/J_psi_branch_correlations.svg",
            format="svg", bbox_inches="tight")

# %% B to Jpsi K array

# Initialise empty array
B_entries_length = 10
B_correlations = np.empty(B_entries_length, dtype=object)

# Storing variables in array
B_correlations[0] = DecayTree["Bplus_ENDVERTEX_CHI2"].array()
B_correlations[1] = DecayTree["Bplus_PT"].array()
B_correlations[2] = DecayTree["Bplus_IPCHI2_OWNPV"].array()
B_correlations[3] = DecayTree["Bplus_DIRA_OWNPV"].array()
B_correlations[4] = DecayTree["J_psi_1S_PT"].array()
B_correlations[5] = DecayTree["Kplus_PT"].array()

abs_Jpsi_P_K_P = np.abs(DecayTree["J_psi_1S_PT"].array()) 
+ np.abs(DecayTree["Kplus_PT"].array())
B_correlations[6] = abs_Jpsi_P_K_P

B_correlations[7] = DecayTree["J_psi_1S_IPCHI2_OWNPV"].array()
B_correlations[8] = DecayTree["Kplus_IPCHI2_OWNPV"].array()



Kplus_v2 = DecayTree["Kplus_MC12TuneV2_ProbNNk"].array()
Kplus_v3 = DecayTree["Kplus_MC12TuneV3_ProbNNk"].array()
Kplus_v4 = DecayTree["Kplus_MC12TuneV4_ProbNNk"].array()
Kplus_v5 = DecayTree["Kplus_MC15TuneV1_ProbNNk"].array()
prob_NN_Kplus = np.empty(len(Kplus_v2))

for i in range(len(Kplus_v2)):
    prob_NN_Kplus[i] = np.mean([
        Kplus_v2[i],
        Kplus_v3[i],
        Kplus_v4[i],
        Kplus_v5[i]
    ])

B_correlations[9] = prob_NN_Kplus

#%% Correlation matrix
from scipy import stats

# Calculating Pearson correlation coefficient and storing in a matrix of coefficients:
    
B_matrix = np.empty([B_entries_length, B_entries_length])

for i in range(B_entries_length):
    for j in range(B_entries_length):
        B_matrix[i, j] = stats.pearsonr(B_correlations[i],
                                        B_correlations[j]).statistic

#%% Plot heatmap
axes_keys = ["B_ENDVERTEX_CHI2", "B_PT", "B_IPCHI2_OWNPV",
             "B_DIRA_OWNPV", "J_psi_1S_PT", "Kplus_PT", "abs_Jpsi_P_K_P",
             "J_psi_1S_IPCHI2_OWNPV", "Kplus_IPCHI2_OWNPV", "prob_NN_Kplus"]

plt.rcParams["font.family"] = "Times New Roman"

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(np.round(B_matrix, 2))
ax.set_xticks(range(len(axes_keys)), labels=axes_keys, rotation=45,
              rotation_mode="xtick", fontsize=17)
ax.set_yticks(range(len(axes_keys)), labels=axes_keys, rotation=45,
              rotation_mode="ytick", fontsize=17)

for i in range(len(axes_keys)):
    for j in range(len(axes_keys)):
        text = ax.text(j, i, f"{B_matrix[i, j]:.2f}",
                       ha="center", va="center", color="w", fontsize=17)

ax.set_title(r"$B^+ \to J/\psi K^+$ correlations", fontsize=17)
fig.tight_layout()
plt.show()

#%% Save figure
fig.savefig("figures/correlations/B_branch_correlations.svg",
            format="svg", bbox_inches="tight")