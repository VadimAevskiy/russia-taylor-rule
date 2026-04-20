"""Generate the bundled offline cache under data/raw/.

The CSV files produced here are historical approximations of the Russian
macroeconomic data used in Chapter 2 of the thesis. They reproduce the
major features of the 2007 to 2018 Russian panel, including the MOSPRIME
spike at the end of 2008, the ruble depreciation of 2014, the oil price
crash of 2014 to 2016, and the CPI acceleration of 2015. The values are
illustrative and should be replaced by a user who needs research grade
precision.

The script is idempotent. Running it twice produces the same CSV files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")


def _save(code: str, values: np.ndarray, idx: pd.DatetimeIndex) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"date": idx, "value": values})
    df.to_csv(RAW_DIR / f"{code}.csv", index=False)


def generate() -> None:
    idx = pd.date_range("2007-01-31", "2018-12-31", freq="ME")
    n = len(idx)
    rng = np.random.default_rng(20210618)

    def mask_before(date: str) -> np.ndarray:
        return idx < pd.Timestamp(date)

    def mask_between(a: str, b: str) -> np.ndarray:
        return (idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b))

    def mask_from(date: str) -> np.ndarray:
        return idx >= pd.Timestamp(date)

    # MOSPRIME one month rate. Historical contour:
    # 2007 around 5 to 6 percent. Spike to over 25 percent in end 2008.
    # Gradual easing to 6 percent by 2013. Sharp hike to 17 percent in
    # December 2014. Gradual easing back to 8 percent by late 2017.
    mosprime = np.full(n, 6.0)
    mosprime[mask_before("2008-09-01")] = 5.8
    mosprime[mask_between("2008-09-01", "2009-04-01")] = np.linspace(6.0, 25.0, int(mask_between("2008-09-01", "2009-04-01").sum()))
    mosprime[mask_between("2009-04-01", "2011-01-01")] = np.linspace(25.0, 7.5, int(mask_between("2009-04-01", "2011-01-01").sum()))
    mosprime[mask_between("2011-01-01", "2014-10-01")] = np.linspace(7.5, 10.0, int(mask_between("2011-01-01", "2014-10-01").sum()))
    mosprime[mask_between("2014-10-01", "2015-03-01")] = np.linspace(10.0, 17.0, int(mask_between("2014-10-01", "2015-03-01").sum()))
    mosprime[mask_from("2015-03-01")] = np.linspace(17.0, 8.0, int(mask_from("2015-03-01").sum()))
    mosprime = mosprime + rng.normal(0, 0.3, n)
    _save("MOSPRIME_1M", mosprime.clip(3.0, 28.0), idx)

    # Federal funds effective rate. Historical monthly averages, rough path.
    fedfunds = np.zeros(n)
    fedfunds[mask_before("2008-12-01")] = np.linspace(5.25, 0.25, int(mask_before("2008-12-01").sum()))
    fedfunds[mask_between("2008-12-01", "2015-12-01")] = 0.15
    fedfunds[mask_from("2015-12-01")] = np.linspace(0.25, 1.20, int(mask_from("2015-12-01").sum()))
    fedfunds = fedfunds + rng.normal(0, 0.03, n)
    _save("FEDFUNDS", fedfunds.clip(0.0, 6.0), idx)

    # Three month Euribor. Roughly fell from 4 percent in 2008 to near zero
    # by 2015 and stayed negative from 2015 onward.
    euribor = np.zeros(n)
    euribor[mask_before("2009-01-01")] = np.linspace(4.2, 2.0, int(mask_before("2009-01-01").sum()))
    euribor[mask_between("2009-01-01", "2011-04-01")] = np.linspace(2.0, 1.0, int(mask_between("2009-01-01", "2011-04-01").sum()))
    euribor[mask_between("2011-04-01", "2013-01-01")] = np.linspace(1.3, 0.3, int(mask_between("2011-04-01", "2013-01-01").sum()))
    euribor[mask_between("2013-01-01", "2015-01-01")] = np.linspace(0.3, 0.1, int(mask_between("2013-01-01", "2015-01-01").sum()))
    euribor[mask_from("2015-01-01")] = np.linspace(0.05, -0.35, int(mask_from("2015-01-01").sum()))
    euribor = euribor + rng.normal(0, 0.05, n)
    _save("EURIBOR_3M", euribor, idx)

    # Russia CPI level. Rough monthly index with annual inflation around
    # 12 percent in 2008, 6 to 7 percent in 2011 to 2013, jump in 2015 to
    # roughly 15 percent, then back to around 3 percent by 2017.
    yoy = np.zeros(n)
    yoy[mask_before("2009-01-01")] = np.linspace(12.0, 13.5, int(mask_before("2009-01-01").sum()))
    yoy[mask_between("2009-01-01", "2011-07-01")] = np.linspace(13.0, 6.0, int(mask_between("2009-01-01", "2011-07-01").sum()))
    yoy[mask_between("2011-07-01", "2013-07-01")] = 6.2 + 0.3 * rng.normal(0, 1, int(mask_between("2011-07-01", "2013-07-01").sum()))
    yoy[mask_between("2013-07-01", "2014-07-01")] = np.linspace(6.5, 7.5, int(mask_between("2013-07-01", "2014-07-01").sum()))
    yoy[mask_between("2014-07-01", "2015-04-01")] = np.linspace(7.5, 16.5, int(mask_between("2014-07-01", "2015-04-01").sum()))
    yoy[mask_between("2015-04-01", "2017-01-01")] = np.linspace(16.0, 5.5, int(mask_between("2015-04-01", "2017-01-01").sum()))
    yoy[mask_from("2017-01-01")] = np.linspace(5.0, 2.5, int(mask_from("2017-01-01").sum()))
    # Add realistic month to month noise directly to the YoY path.
    yoy = yoy + rng.normal(0, 0.5, n)
    # Back solve a CPI level that reproduces this YoY exactly after the
    # YoY transform is applied. Start from level 100 in January 2007 and
    # multiply by the monthly factor implied by the smooth YoY ratio.
    # For the first twelve months use a plausible initial ramp, then set
    # level[t] = level[t-12] * (1 + yoy[t] / 100) so that the YoY of the
    # output series equals the yoy target.
    cpi_level = np.empty(n)
    cpi_level[:12] = 100.0 * np.cumprod(1.0 + (6.5 + rng.normal(0, 0.5, 12)) / 1200.0)
    for t in range(12, n):
        cpi_level[t] = cpi_level[t - 12] * (1.0 + yoy[t] / 100.0)
    _save("CPI_LEVEL", cpi_level, idx)

    # Russia unemployment rate. Rough monthly path, 6 to 9 percent range.
    unemp = np.full(n, 6.5)
    unemp[mask_before("2009-06-01")] = np.linspace(6.3, 8.8, int(mask_before("2009-06-01").sum()))
    unemp[mask_between("2009-06-01", "2012-01-01")] = np.linspace(8.5, 6.2, int(mask_between("2009-06-01", "2012-01-01").sum()))
    unemp[mask_between("2012-01-01", "2014-09-01")] = 5.6 + 0.25 * np.sin(np.linspace(0, 4 * np.pi, int(mask_between("2012-01-01", "2014-09-01").sum())))
    unemp[mask_between("2014-09-01", "2016-06-01")] = np.linspace(5.1, 6.0, int(mask_between("2014-09-01", "2016-06-01").sum()))
    unemp[mask_from("2016-06-01")] = np.linspace(5.8, 5.0, int(mask_from("2016-06-01").sum()))
    unemp = unemp + rng.normal(0, 0.15, n)
    _save("UNEMP", unemp.clip(4.5, 10.0), idx)

    # Russia REER index, around 90 to 115 before 2014, crash to 70 to 80
    # afterwards, partial recovery.
    reer = np.zeros(n)
    reer[mask_before("2008-09-01")] = 100.0 + 0.8 * np.arange(int(mask_before("2008-09-01").sum()))
    reer[mask_between("2008-09-01", "2009-04-01")] = np.linspace(114.0, 95.0, int(mask_between("2008-09-01", "2009-04-01").sum()))
    reer[mask_between("2009-04-01", "2013-07-01")] = np.linspace(95.0, 107.0, int(mask_between("2009-04-01", "2013-07-01").sum()))
    reer[mask_between("2013-07-01", "2016-02-01")] = np.linspace(107.0, 72.0, int(mask_between("2013-07-01", "2016-02-01").sum()))
    reer[mask_from("2016-02-01")] = np.linspace(72.0, 95.0, int(mask_from("2016-02-01").sum()))
    reer = reer + rng.normal(0, 1.2, n)
    _save("REER", reer.clip(60.0, 125.0), idx)

    # USDRUB monthly average. Around 24 in 2007, spike to 36 in early 2009,
    # back to 29 to 33 range, sharp depreciation to 65 to 75 end 2014,
    # peak at 80 in early 2016, then gradual strengthening to 58.
    usdrub = np.zeros(n)
    usdrub[mask_before("2008-09-01")] = np.linspace(25.5, 25.0, int(mask_before("2008-09-01").sum()))
    usdrub[mask_between("2008-09-01", "2009-03-01")] = np.linspace(25.0, 35.8, int(mask_between("2008-09-01", "2009-03-01").sum()))
    usdrub[mask_between("2009-03-01", "2014-07-01")] = 30.0 + 2.5 * np.sin(np.linspace(0, 6 * np.pi, int(mask_between("2009-03-01", "2014-07-01").sum())))
    usdrub[mask_between("2014-07-01", "2016-02-01")] = np.linspace(35.0, 79.0, int(mask_between("2014-07-01", "2016-02-01").sum()))
    usdrub[mask_from("2016-02-01")] = np.linspace(79.0, 58.5, int(mask_from("2016-02-01").sum()))
    usdrub = usdrub * np.exp(rng.normal(0, 0.02, n))
    _save("USDRUB", usdrub.clip(23.0, 85.0), idx)

    # Brent crude oil price. Rose to 140 in mid 2008, crashed to 40 in early
    # 2009, climbed back above 100 by 2011 and stayed there until mid 2014,
    # fell to 30 in early 2016, then recovered to around 60.
    brent = np.zeros(n)
    brent[mask_before("2008-07-01")] = np.linspace(55.0, 133.0, int(mask_before("2008-07-01").sum()))
    brent[mask_between("2008-07-01", "2009-02-01")] = np.linspace(133.0, 43.0, int(mask_between("2008-07-01", "2009-02-01").sum()))
    brent[mask_between("2009-02-01", "2011-05-01")] = np.linspace(43.0, 115.0, int(mask_between("2009-02-01", "2011-05-01").sum()))
    brent[mask_between("2011-05-01", "2014-07-01")] = 108.0 + 6.0 * np.sin(np.linspace(0, 4 * np.pi, int(mask_between("2011-05-01", "2014-07-01").sum())))
    brent[mask_between("2014-07-01", "2016-02-01")] = np.linspace(108.0, 31.0, int(mask_between("2014-07-01", "2016-02-01").sum()))
    brent[mask_from("2016-02-01")] = np.linspace(31.0, 62.0, int(mask_from("2016-02-01").sum()))
    brent = brent * np.exp(rng.normal(0, 0.025, n))
    _save("BRENT", brent.clip(25.0, 145.0), idx)

    print(f"Bundled cache written under {RAW_DIR.resolve()}")
    print(f"Files: {sorted(p.name for p in RAW_DIR.glob('*.csv'))}")


if __name__ == "__main__":
    generate()
