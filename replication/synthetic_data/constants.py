# Cached CBOE index levels, used by tests.py when USE_CACHED_DATA = True.
# Raw index levels, as published (not converted): tests.py does the conversion.
# Source: https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{VIX,SKEW}_History.csv

CACHE_DATE = "2026-12-21"
VIX_CLOSE = 17.00   # VIX_History.csv, CLOSE column (annualized 30-day vol, in %)
SKEW_INDEX = 150.70  # SKEW_History.csv, SKEW column (SKEW = 100 - 10 * 30-day skewness)
