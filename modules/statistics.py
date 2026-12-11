#%% Preamble
import numpy as np

#%% Gaussian function
def gauss(x, *p):
    A, mu, sigma = p
    return A*np.exp(-((x-mu)**2) / (2*(sigma**2)))

#%% Exponential function
def exponential(x, x0, *p):
    y0, A, R0 = p
    return y0 + A*np.exp(R0 * (x - x0))