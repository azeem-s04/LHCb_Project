#%% Preamble
import numpy as np

#%% Gaussian function
def gauss(x, *p):
    A, mu, sigma = p
    return A*np.exp(-((x-mu)**2) / (2*(sigma**2)))

