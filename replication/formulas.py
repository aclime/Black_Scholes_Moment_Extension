import numpy as np
#import pandas as pd
#import matplotlib.pyplot as plt
from scipy.stats import norm
import math

S=1
K=1
r=0.1
F=S*np.exp(r)
sigma=0.2
skew=-0.5
kurt=2

def d(i,S,K,r,sigma):
    """d_i = (log(F/K) + sigma^2/2)/sigma + (1-i)*sigma, with F = S*e^r"""
    F=S*np.exp(r)
    return (np.log(F/K)+(0.5*sigma**2))/sigma + (1-i)*sigma

def Black_Scholes_Call(S,K,r,sigma):
    Nd1 = norm.cdf(d(1,S,K,r,sigma))
    Nd2 = norm.cdf(d(2,S,K,r,sigma))
    return S * Nd1 - K * np.exp(-r) * Nd2


def He(n,x):
    """
    Hermite polynomial of degree n evaluated at x, defined recursively.
    """
    if n == 0:
        return 1
    elif n == 1:
        return x
    else:
        return x * He(n-1,x) - (n-1) * He(n-2,x)

def b(i,S,K,r,sigma):
    """weighted least-squares coefficient
    b_i = sigma^i/i! * F * N(d1) + sum_{j=2}^{i} sigma^{j-1} * He_{i-j}(-d2) * F/i! * n(d1)
    b_0 = 0 by convention (Corollary 1)
    """
    if i < 1:
        return 0.0
    F = S*np.exp(r)
    d1, d2 = d(1,S,K,r,sigma), d(2,S,K,r,sigma)
    res = 0.0
    for j in range(2,i+1):
        res += sigma**(j-1)*He(i-j,-d2)
    res *= F/math.factorial(i)*norm.pdf(d1)
    res += sigma**i/math.factorial(i) * F * norm.cdf(d1)
    return res

def a(S,K,r,sigma):
    """weighted least-squares coefficient
    a = F*N(d1) - K*N(d2)
    """
    F = S*np.exp(r)
    return F*norm.cdf(d(1,S,K,r,sigma)) - K*norm.cdf(d(2,S,K,r,sigma))

def c(n,S,K,r,sigma):
    """weighted least-squares coefficient
    c_n = sigma^n/n! * [e^{sigma^2} F N(d0) - K N(d1) - a - sum_{i=1}^{n-1} sigma^i b_i]
                     / [e^{sigma^2} - sum_{i=0}^{n-1} sigma^{2i}/i!]
    """
    F = S*np.exp(r)
    denom = np.exp(sigma**2)
    for i in range(0,n):
        denom -= sigma**(2*i)/math.factorial(i)
    num = np.exp(sigma**2)*F*norm.cdf(d(0,S,K,r,sigma)) - K*norm.cdf(d(1,S,K,r,sigma)) - a(S,K,r,sigma)
    for i in range(1,n):
        num -= sigma**i * b(i,S,K,r,sigma)
    return sigma**n/math.factorial(n) * num/denom

def beta(i,S,K,r,sigma):
    """beta coefficient in Black-Scholes expansion
    beta_i = b_i - sigma/i * b_{i-1}"""
    return b(i,S,K,r,sigma) - sigma/i * b(i-1,S,K,r,sigma)

def gamma(n,S,K,r,sigma):
    """gamma coefficient in Black-Scholes expansion
    gamma_n = c_n - sigma/n * b_{n-1}"""
    return c(n,S,K,r,sigma) - sigma/n * b(n-1,S,K,r,sigma)

# E[H_n(S_T)] keyed by n. E[H_2] = 0 when sigma^2 = -2E[log(S/F)] (VIX sigma), which is
# the assumption behind eqs (14)-(16); use a nonzero value only for a non-VIX sigma.
E_H = {2: 0.0, 3: skew, 4: kurt}

def Black_Scholes_Call_Expansion(n,S,K,r,sigma,E_H):
    """Eq (9): Call_n = BS + e^{-r} sum_{i=2}^{n-1} beta_i E[H_i] + e^{-r} gamma_n E[H_n]"""
    res = Black_Scholes_Call(S,K,r,sigma)
    if n < 2:  # E[H_1] = 0, so Call_0 = Call_1 = BS
        return res
    corr = gamma(n,S,K,r,sigma) * E_H[n]
    for i in range(2,n):
        corr += beta(i,S,K,r,sigma) * E_H[i]
    return res + np.exp(-r) * corr
