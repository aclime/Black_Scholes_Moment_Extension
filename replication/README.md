# Replication: Black-Scholes with Higher Moments

This folder replicates the option valuation formulas in Heston & Todorov, *Pricing and Hedging Options with Higher Moments* (draft of December 2, 2026; [`../reference_materials/7028238.pdf`](../reference_materials/7028238.pdf)). The goal is equation (9) up to $n = 4$, together with its special case, equation (15).

```
replication/
├── formulas.py                  # the paper's formulas
└── synthetic_data/
    ├── tests.py                 # runs the formulas on VIX/SKEW-based inputs
    ├── constants.py             # cached VIX and SKEW levels
    └── test_outputs.txt         # output of the last run of tests.py
```

## Conventions

- **Time to expiry is normalized to $T = 1$.** The paper writes every formula this way: $r$ is the risk-free rate *to expiration*, and $\sigma$ is the total (not annualized) volatility to expiration. To use a different maturity, pass $rT$ and $\sigma\sqrt{T}$.
- **Forward price.** $F = S_0 e^{r}$, so $S_0 = e^{-r}F$ (Proposition 2, p. 10). Every function takes `S` and computes `F` internally.
- **Standardized log-return.** $z = \dfrac{\log(S/F) + \sigma^2/2}{\sigma}$, where $S$ is the terminal stock price. Under Black-Scholes, $z \sim N(0,1)$.
- $N(\cdot)$ is the standard normal CDF and $n(\cdot)$ its density.
- Every function has the signature `f(i_or_n, S, K, r, sigma)`, except `Black_Scholes_Call(S, K, r, sigma)` and `Black_Scholes_Call_Expansion`, which also takes `E_H`.

## Formulas in `formulas.py`

| Function | Paper reference | Section | Page |
|---|---|---|---|
| `d(i, …)` | definition of $d_i$, Proposition 1 | 2 | 8 |
| `Black_Scholes_Call` | first terms of eq. (9) and eq. (14) | 3 | 10–11 |
| `He(n, x)` | Hermite polynomials $He_n$ | 1 | 5 |
| `a` | $a$, Proposition 1 | 2 | 8 |
| `b(i, …)` | $b_i$, Proposition 1 | 2 | 8 |
| `c(n, …)` | $c_n$, Proposition 1 | 2 | 8 |
| `beta(i, …)` | $\beta_i$, Corollary 1, eq. (8) | 2 | 8 |
| `gamma(n, …)` | $\gamma_n$, Corollary 1, eq. (8) | 2 | 8 |
| `Black_Scholes_Call_Expansion` | Proposition 2, eq. (9); Corollary 2, eqs. (14)–(16) | 3 | 10–11 |

### `d(i, S, K, r, sigma)`: Section 2, p. 8

$$
d_i = \frac{\log(F/K) + \sigma^2/2}{\sigma} + (1-i)\,\sigma
$$

The code uses $d_0$, $d_1$ and $d_2$. With $F = Se^{r}$, $d_1$ and $d_2$ are the usual Black-Scholes values, and $d_0 = d_1 + \sigma$.

### `Black_Scholes_Call(S, K, r, sigma)`: Section 3, pp. 10–11

$$
\text{Call}_{BS} = S_0 N(d_1) - K e^{-r} N(d_2)
$$

These are the first terms of eq. (9), and all of eq. (14).

### `He(n, x)`: Section 1, p. 5

These are the probabilists' Hermite polynomials. The code computes them with the recurrence

$$
He_0(x) = 1, \qquad He_1(x) = x, \qquad He_n(x) = x\,He_{n-1}(x) - (n-1)\,He_{n-2}(x),
$$

which gives the polynomials listed on p. 5: $He_2(x) = x^2 - 1$, $He_3(x) = x^3 - 3x$ and $He_4(x) = x^4 - 6x^2 + 3$. The implementation is recursive, so its cost grows exponentially with $n$. That is fine for $n \le 4$.

### `a`, `b`, `c`: weighted least-squares coefficients, Proposition 1, Section 2, p. 8

Proposition 1 approximates the call payoff by $a + \sum_{i=1}^{n-1} b_i He_i(z) + c_n H_n(S)$. The coefficients are chosen to minimize the normal-weighted squared error in eq. (7) (p. 7). The function $H_n$ is defined in eq. (2) (p. 5) as

$$
H_n(S) = \frac{n!}{\sigma^n}\left(\frac{S}{F} - \sum_{i=0}^{n-1}\frac{\sigma^i}{i!}He_i(z)\right).
$$

The minimizing coefficients are:

$$
a = F N(d_1) - K N(d_2)
$$

$$
b_i = \frac{\sigma^i}{i!} F N(d_1) + \frac{n(d_1)}{i!} F \sum_{j=2}^{i} \sigma^{j-1} He_{i-j}(-d_2), \qquad b_0 = 0
$$

$$
c_n = \frac{\sigma^n}{n!}\,
\frac{e^{\sigma^2} F N(d_0) - K N(d_1) - a - \sum_{i=1}^{n-1}\sigma^i b_i}
     {e^{\sigma^2} - \sum_{i=0}^{n-1}\frac{\sigma^{2i}}{i!}}
$$

The convention $b_0 = 0$ comes from Corollary 1. It makes $\beta_1 = b_1$ in the code. Note that $a$ is the *undiscounted* forward value, so $e^{-r}a$ equals the Black-Scholes price.

**Check against the paper.** For $S = K = 1$, $r = 0.1$ and $\sigma = 0.2$, the closed forms above match a direct numerical projection of the payoff (quadrature) to 10 decimal places for $a$, $b_1$–$b_4$, $c_3$ and $c_4$.

### `beta`, `gamma`: Corollary 1, eq. (8), Section 2, p. 8

Rewriting the payoff approximation in terms of the $H_i$ factors gives

$$
\max(S-K, 0) \approx a + \sum_{i=1}^{n-1}\beta_i H_i(S) + \gamma_n H_n(S),
$$

$$
\beta_i = b_i - \frac{\sigma}{i}\, b_{i-1}, \qquad \gamma_n = c_n - \frac{\sigma}{n}\, b_{n-1}.
$$

### `Black_Scholes_Call_Expansion(n, S, K, r, sigma, E_H)`: Proposition 2 and Corollary 2, Section 3, pp. 10–11

This function computes eq. (9):

$$
\text{Call}_n = S_0 N(d_1) - K e^{-r} N(d_2) + e^{-r}\sum_{i=2}^{n-1}\beta_i\, E[H_i(S)] + e^{-r}\gamma_n\, E[H_n(S)]
$$

`E_H` is a dictionary `{2: E[H_2], 3: E[H_3], 4: E[H_4]}`. These moments are inputs; the code does not compute them. In the paper they are the model-free portfolio values from eqs. (1), (3) and (4) (Section 1, pp. 4–5):

$$
E[H_2(S)] = -\frac{2}{\sigma^2}E\left[\log\frac{S}{F}\right] - 1, \qquad
\text{SKEW} = E[H_3(S)], \qquad
\text{KURT} = E[H_4(S)].
$$

- **$n < 2$:** the function returns the Black-Scholes price, because $E[H_1(S)] = E[S/F - 1]/\sigma = 0$ for any distribution.
- **$E[H_2] = 0$:** this holds when $\sigma^2 = -2E[\log(S/F)]$, the VIX variance of eq. (1). In that case eq. (9) reduces to Corollary 2 (p. 11):

$$
\text{Call}_0 = \text{Call}_1 = \text{Call}_2 = S_0 N(d_1) - K e^{-r} N(d_2) \tag{14}
$$

$$
\text{Call}_3 = S_0 N(d_1) - K e^{-r} N(d_2) + e^{-r}\gamma_3 \times \text{SKEW} \tag{15}
$$

$$
\text{Call}_4 = S_0 N(d_1) - K e^{-r} N(d_2) + e^{-r}\beta_3 \times \text{SKEW} + e^{-r}\gamma_4 \times \text{KURT} \tag{16}
$$

- **Higher orders:** the function supports any $n$ for which `E_H` has entries $2, \dots, n$. Passing $n > 4$ with the default dictionary raises a `KeyError`.

### Known limitation: precision of $c_n$ at small $\sigma$

The numerator and denominator of $c_n$ are each a small number computed as the difference of two numbers near 1. For $\sigma \gtrsim 0.1$ the results are accurate to about $10^{-12}$. For daily-scale volatility ($\sigma \approx 0.01$, as in the paper's 0DTE application) with $n = 4$, the denominator rounds to exactly 0 and $c_4$ is unreliable.

An equivalent form avoids the cancellation. It follows from the Hermite generating function $S/F = \sum_{i\ge 0}\frac{\sigma^i}{i!}He_i(z)$:

$$
c_n = \frac{\sigma^n}{n!}\,\frac{\sum_{i\ge n}\sigma^i b_i}{\sum_{i\ge n}\sigma^{2i}/i!}
$$

This form is not implemented yet.

## Tests: `synthetic_data/tests.py`

The script evaluates every formula for one set of inputs and writes the results to `synthetic_data/test_outputs.txt`. It prints values for inspection; it has no assertions, so it cannot pass or fail on its own.

### Inputs

| Input | Value | Source |
|---|---|---|
| $S_0$, $K$ | 1, 1 | fixed (at the money) |
| $r$ | 0.1 | fixed |
| $\sigma$ | VIX / 100 | CBOE VIX close |
| $E[H_2]$ | 0 | assumes $\sigma$ is the VIX variance, so eq. (15) applies |
| $E[H_3]$ (SKEW) | $-(\text{SKEW} - 100)/10 \,/\, \sqrt{12}$ | CBOE SKEW index |
| $E[H_4]$ (KURT) | 2 | fixed input |
| $n$ | 3 | order of the expansion |

**Data source.** If `USE_CACHED_DATA = True` (the default), the script reads the raw index levels `VIX_CLOSE` and `SKEW_INDEX` from `synthetic_data/constants.py` (cached on 2026-12-21: VIX 17.00, SKEW 150.70). If `False`, it downloads `VIX_History.csv` and `SKEW_History.csv` from CBOE and uses the latest row. To refresh the cache, edit the three values in `constants.py`.

**Horizons.** The formulas assume $T = 1$ year, and the two CBOE indices are converted differently:

- **VIX** is already an annualized volatility, so it is used directly as the 1-year $\sigma$.
- **SKEW** is defined as $100 - 10\times$ the 30-day risk-neutral skewness. Under i.i.d. returns skewness scales like $1/\sqrt{T}$, so the 30-day value is divided by $\sqrt{12}$ to get a 1-year value.

Both conversions are approximations: VIX itself is a 30-day measure, and CBOE's standardized skewness only approximately equals the paper's $E[H_3(S)]$ from eq. (3). `KURT = 2` is not rescaled. If it is a 30-day excess kurtosis, it should be divided by 12, since excess kurtosis scales like $1/T$.

### What the script computes

1. **Model inputs:** the data source, the raw VIX and SKEW levels, and the converted parameters.
2. **WLS coefficients:** $a$ and, for $i = 1,\dots,n$, the values $b_i$, $\beta_i$, $c_i$ and $\gamma_i$.
3. **Option prices:** the Black-Scholes price, and $\text{Call}_i$ from eq. (9) for $i = 2,\dots,n$.

### Checks to make on the output

- $\beta_1 = b_1$ and $\gamma_1 = c_1$, because $b_0 = 0$.
- $\beta_i = b_i - \frac{\sigma}{i}b_{i-1}$ and $\gamma_i = c_i - \frac{\sigma}{i}b_{i-1}$ (Corollary 1).
- $\text{Call}_2$ equals the Black-Scholes price, because $E[H_2] = 0$ (eq. 14).
- $\text{Call}_3 = \text{BS} + e^{-r}\gamma_3 \times \text{SKEW}$ (eq. 15).

Results with the cached data ($\sigma = 0.17$, SKEW $= -1.4636$):

| | Value |
|---|---|
| Black-Scholes = $\text{Call}_2$ | 0.122910 |
| $\gamma_3$ | −0.0053069 |
| $\text{Call}_3$ | 0.129938 |

### How to run

From the **repository root**, because the output path `replication/synthetic_data/test_outputs.txt` is relative to the current directory:

```bash
# one-time setup: virtual environment with the dependencies
python3 -m venv env
env/bin/pip install -r requirements.txt   # needs numpy, scipy and pandas

# run
env/bin/python replication/synthetic_data/tests.py
cat replication/synthetic_data/test_outputs.txt
```

The script adds `replication/` to `sys.path` so that it can import `formulas.py`, and imports `constants.py` from its own folder. To change the inputs, edit `USE_CACHED_DATA`, `S`, `K`, `r`, `kurt` or `n` at the top of `tests.py`. Setting `n = 4` uses `kurt`.
