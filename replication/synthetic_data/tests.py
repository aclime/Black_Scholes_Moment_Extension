import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from formulas import (Black_Scholes_Call_Expansion, 
                      Black_Scholes_Call,
                      a,b,c,
                      beta, gamma,
                    )

USE_CACHED_DATA = True  # True: use cached levels in constants.py; False: download latest from CBOE

if USE_CACHED_DATA:
    from constants import VIX_CLOSE, SKEW_INDEX
    vix_level, skew_level = VIX_CLOSE, SKEW_INDEX
else:
    vix_df=pd.read_csv('https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv')
    skew_df=pd.read_csv('https://cdn-api.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv')
    vix_level = vix_df.iloc[-1]['CLOSE']
    skew_level = skew_df.iloc[-1]['SKEW']

# Horizon: formulas.py uses T = 1 year.
# VIX is already an annualized vol, so it is used as-is for T = 1.
# SKEW is a 30-day skewness (SKEW = 100 - 10*skew); under iid returns skewness
# scales with 1/sqrt(T), so the 1-year skewness is the 30-day value / sqrt(12).
latest_vix = vix_level/100
latest_skew = -(skew_level-100)/10 / np.sqrt(12)

S=1
K=1
r=0.1
F=S*np.exp(r)
#T (normalized to 1 year)
sigma=latest_vix
skew=latest_skew
kurt=2 #steve's input

# E[H_n(S_T)] keyed by n. E[H_2] = 0 when sigma^2 = -2E[log(S/F)] (VIX sigma), which is
# the assumption behind eqs (14)-(16); use a nonzero value only for a non-VIX sigma.
E_H = {2: 0.0, 3: skew, 4: kurt}

n=3 #approximation order for expansion

output_filename = 'replication/synthetic_data/test_outputs.txt'
with open(output_filename, 'w') as fh:
        
    fh.write(f"--- Model Inputs ---\n")
    fh.write(f"data source = {'cached (constants.py)' if USE_CACHED_DATA else 'CBOE download'}\n")
    fh.write(f"VIX level = {vix_level}, SKEW level = {skew_level}\n")
    fh.write(f"n (order of approximation) = {n}\n")
    fh.write(f"S_0 = {S}\n")
    fh.write(f"K = {K}\n")
    fh.write(f"r = {r}\n")
    fh.write(f"F = {F}\n")
    fh.write(f"sigma = {sigma}\n")
    fh.write(f"skew = {skew}\n")
    fh.write(f"kurt = {kurt}\n")
    fh.write("\n\n")

    fh.write(f"--------- WLS Coefficients ---------\n")
    fh.write(f"a = {a(S,K,r,sigma)}\n")
    for i in range(1,n+1):
        fh.write(f"b_{i} = {b(i,S,K,r,sigma)}\n")
        fh.write(f"β_{i} = {beta(i,S,K,r,sigma)}\n")

        fh.write(f"c_{i} = {c(i,S,K,r,sigma)}\n")
        fh.write(f"γ_{i} = {gamma(i,S,K,r,sigma)}\n")
    fh.write("\n\n")

    fh.write(f"--------- Option Prices ---------\n")
    fh.write(f"Black-Scholes Call Price = {Black_Scholes_Call(S,K,r,sigma)}\n")
    for i in range(2,n+1):
        fh.write(f"Black-Scholes Call Expansion Price (n={i}) = {Black_Scholes_Call_Expansion(i,S,K,r,sigma,E_H)}\n")
    fh.write("\n\n")