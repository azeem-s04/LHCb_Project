#%% Preamble
import numpy as np
from scipy.special import erf

#%% Gaussian function
def gauss(x, *p):
    A, mu, sigma = p
    return A*np.exp(-((x-mu)**2) / (2*(sigma**2)))

#%% Exponential function
def exponential(x, x0, *p):
    y0, A, R0 = p
    return y0 + A*np.exp(R0 * (x - x0))

#%% Crystal Ball function
def CrystalBall(x, *p):
    H, alpha, n, mu, sigma = p
    A = ((n/np.abs(alpha))**n) * np.exp(-(np.abs(alpha)**2)/2)
    B = (n / np.abs(alpha)) - np.abs(alpha)
    C = (n / np.abs(alpha)) * (1/(n-1)) * np.exp(-(np.abs(alpha)**2)/2)
    D = np.sqrt(np.pi / 2) * (1 + erf(np.abs(alpha) / np.sqrt(2)))
    N = 1 / (sigma * (C + D))
    
    t = (x - mu) / sigma
    
    gaussian = np.exp(-(t**2) / 2)
    tail = A * (B - t)**(-n)
    
    # np.where(condition, [x, y, ]): return x if condition True, y if False
    return H * N * np.where(t > - np.abs(alpha), gaussian, tail)