#%% Preamble
import numpy as np
from scipy.special import erf

#%% General functions

def exponential(x, x0, *p):
    a0, A_B, R0 = p
    return a0 + A_B*np.exp(R0 * (x - x0))

def linear(x, x0, *p):
    a0, a1 = p
    return a0 + a1*(x - x0)

def quadratic(x, x0, *p):
    a0, a1, a2 = p
    return a0 + a1*(x - x0) + a2*((x - x0)**2)

#%% Gaussian function
def gauss(x, *p):
    A, mu, sigma = p
    return A*np.exp(-((x-mu)**2) / (2*(sigma**2)))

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

#%% S+B models

def gauss_linear(x, x0, *p):
    A, mu, sigma, a0, a1 = p
    
    signal = gauss(x, A, mu, sigma)
    background = linear(x, x0, a0, a1)
    
    return signal + background

#def GL(x, *p):
#    return gauss_linear(x, x0, *p) # ignore error- x0 defined in main file

def gauss_quadratic(x, x0, *p):
    A, mu, sigma, a0, a1, a2 = p
    
    signal = gauss(x, A, mu, sigma)
    background = quadratic(x, x0, a0, a1, a2)
    
    return signal + background

def gauss_exponential(x, x0, *p):
    A, mu, sigma, a0, A_B, R0 = p
    
    signal = gauss(x, A, mu, sigma)
    background = exponential(x, x0, a0, A_B, R0)
    
    return signal + background

def crystal_linear(x, x0, *p):
    H, alpha, n, mu, sigma, a0, a1 = p
    
    signal = CrystalBall(x, H, alpha, n, mu, sigma)
    background = linear(x, x0, a0, a1)
    
    return signal + background

def crystal_quadratic(x, x0, *p):
    H, alpha, n, mu, sigma, a0, a1, a2 = p
    
    signal = CrystalBall(x, H, alpha, n, mu, sigma)
    background = quadratic(x, x0, a0, a1, a2)
    
    return signal + background

def crystal_exponential(x, x0, *p):
    H, alpha, n, mu, sigma, a0, A_B, R0 = p
    
    signal = CrystalBall(x, H, alpha, n, mu, sigma)
    background = exponential(x, x0, a0, A_B, R0)
    
    return signal + background