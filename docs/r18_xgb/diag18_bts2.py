"""Diagnostic (post hoc, report only): does the forensics-2 back-to-school v2 layer (C's layer) still help on top of the
R18x blend (R17 LGB + XGB trees)? Same layer settings and 2013 history as bts_final.py on the 2014-07-31 window.
Compares clean-row raw RMSPE for base (R17 blend), arm (R18x), null (12 LGB), each with and without the layer."""
import sys
import numpy as np, pandas as pd
F2 = '/home/manjot23309/kush_work/improve_2026-12-04/runs/forensics2'
sys.path.insert(0, F2)
from lib2 import load_r17_frames, rm, ROOT  # noqa: E402
exec(open(F2 + '/bts_common.py').read())
BEST = dict(off='offF', lo=-7, hi=14, grp='ga', shrink=0.75, demean=False, only_c=True, store=0.8, store_groups=('SH_c',))
X18 = ROOT / 'runs/subtenth_r18_xgb/preds/predictions'
R17P = ROOT / 'runs/subtenth_r17/preds/predictions'
keys = ['Store', 'Date', 'Sales', 'Horizon']
V = load_r17_frames(); H13 = hist_tables([2013])
for w, year in (('2014-07-31', 2014), ('2014-09-17', 2014)):
    f = V[V.Window.eq(w)][['Store', 'Date', 'Sales', 'Horizon', 'p', 'n', 'Clean', 'DayOfWeek', 'Promo']].reset_index(drop=True)
    f['Date'] = f.Date.dt.strftime('%Y-%m-%d')
    def members(folder, kind, seeds):
        out = []
        for s in seeds:
            q = pd.read_csv(folder / f'{w}_{kind}_seed{s}.csv.gz').astype({'Sales': float})
            j = f[keys].merge(q, on=keys, how='left', validate='one_to_one')
            assert j.Prediction.notna().all() and len(j) == len(f)
            out.append(np.log1p(j.Prediction.to_numpy(float)))
        return out
    lgb, xgb, nul = members(R17P, 'r17', range(1, 7)), members(X18, 'x18', range(1, 7)), members(X18, 'r17', range(7, 13))
    nn = np.log1p(f.n.to_numpy())
    preds = {'base R17': np.expm1(0.7 * np.mean(lgb, 0) + 0.3 * nn),
             'arm R18x': np.expm1(0.7 * np.mean(lgb + xgb, 0) + 0.3 * nn),
             'null 12LGB': np.expm1(0.7 * np.mean(lgb + nul, 0) + 0.3 * nn)}
    assert np.allclose(preds['base R17'], f.p.to_numpy(), rtol=1e-9)
    cm = f.Clean.to_numpy(); y = f.Sales.to_numpy(float)
    f['Date'] = pd.to_datetime(f.Date)
    print(f'== window {w} (clean rows {cm.sum()}), raw RMSPE')
    res = {}
    for name, p in preds.items():
        k = correction(f.assign(p=p)[['Store', 'Date', 'DayOfWeek', 'Promo', 'p']], year, H13, **BEST)
        res[name] = (rm((p / y - 1)[cm]), rm((p * np.exp(k) / y - 1)[cm]))
        print(f'  {name:11s} no layer {res[name][0]:.5f}  +bts2 {res[name][1]:.5f}  layer gain {res[name][0] - res[name][1]:+.5f}  rows changed {int((np.abs(k) > 1e-12).sum())}')
    print(f'  arm+bts2 vs base+bts2 (=D vs C analogue): {res["base R17"][1] - res["arm R18x"][1]:+.5f}; '
          f'null+bts2 vs base+bts2: {res["base R17"][1] - res["null 12LGB"][1]:+.5f}')
