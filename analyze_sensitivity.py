"""Summarize calibration statistics used to guide quantization."""
from pathlib import Path
import numpy as np
from doit_dt.format import LAYERS

ROOT=Path(__file__).resolve().parent
S=np.load(ROOT/'.runtime/v2/sensitivity.npz')
counts=S['counts']; prob=S['prob_sum']; xe=S['x_energy']; he=S['h_energy']; de=S['d_energy']
print('tokens',int(S['tokens']),'routes',int(counts.sum()),'active experts',int((counts>0).sum()),'of',counts.size)
print('route count percentiles',np.percentile(counts,[0,25,50,75,90,95,99,100]))
print('prob sum percentiles',np.percentile(prob,[0,25,50,75,90,95,99,100]))
for k,l in enumerate(LAYERS):
 a=counts[k]
 print(f'layer {l:2d}: active {int((a>0).sum()):3d}/512 routes {int(a.sum()):6d} max {int(a.max()):4d} prob {prob[k].sum():8.1f} xE {xe[k].sum():9.2f} hE {he[k].sum():10.2f} dE {de[k].sum():10.2f}')
print('layer totals x',np.array([v.sum() for v in xe]))
print('layer totals h',np.array([v.sum() for v in he]))
print('layer totals d',np.array([v.sum() for v in de]))
print('expert count nonzero by layer',[(counts[k]>0).sum() for k in range(len(LAYERS))])
