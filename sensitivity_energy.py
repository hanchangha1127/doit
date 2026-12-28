"""First-order output sensitivity of each routed projection on calibration routes."""
from pathlib import Path
import numpy as np
import torch

from doit_dt.format import LAYERS, STRIDE, expert_offset
from doit_dt.reader import Part
from train_codebooks import MX

ROOT=Path(__file__).resolve().parent
NATIVE=ROOT.parent/'NemoChonk-Nano-95B-A7B-Preview-DT-Native'
S=np.load(ROOT/'.runtime/v2/sensitivity.npz')
counts=S['counts']; xe=S['x_energy']; he=S['h_energy']; de=S['d_energy']


def up_norms():
    out=[]
    with Part(NATIVE,'core') as p:
        for l in LAYERS:
            raw=p.get(f'layers.{l}.routed_expert_up_proj.weight')
            w=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).view(3072,768).float()
            out.append((w*w).sum(0).numpy())
    return np.stack(out)


def decode(raw, rows, cols, h):
    half=raw[h*STRIDE//2:(h+1)*STRIDE//2]
    n=rows*cols
    nib=np.frombuffer(half[:n//2],np.uint8)
    codes=np.empty(n,np.uint8)
    codes[0::2]=nib&15;codes[1::2]=nib>>4
    val=MX[codes].reshape(rows,cols).astype(np.float32)
    scales=np.frombuffer(half[n//2:],np.uint8).astype(np.int32)
    # Each scale covers 32 values in row-major order; rows divisible by 32.
    val*=np.exp2(scales-127).astype(np.float32).repeat(32).reshape(rows,cols)
    return val


def main():
    up=up_norms()
    with Part(NATIVE,'experts') as p:
        s1=[];s2=[];layers=[]
        for k,l in enumerate(LAYERS):
            for ei in range(0,512,16):
                slot=k*512+ei
                p.fp.seek(expert_offset(slot))
                raw=p.fp.read(STRIDE)
                w1=decode(raw,4096,768,0);w2=decode(raw,768,4096,1)
                w2n=(w2*w2).sum(0)
                a=(w1*w1)@xe[k,ei]
                s1.append(float((a*de[k,ei]*w2n).sum()))
                b=(w2*w2)@he[k,ei]
                s2.append(float((b*up[k]).sum()))
                layers.append(k)
        s1=np.array(s1).reshape(len(LAYERS),32);s2=np.array(s2).reshape(len(LAYERS),32)
        print('total S1 W1',s1.sum(),'S2 W2',s2.sum(),'ratio',s1.sum()/s2.sum())
        for k,l in enumerate(LAYERS):
            print(f'{l:2d} W1 {s1[k].sum():12.3e} W2 {s2[k].sum():12.3e} ratio {s1[k].sum()/max(s2[k].sum(),1e-20):7.3f}')
        np.savez(ROOT/'.runtime/v2/energy_sensitivity_sample.npz',s1=s1,s2=s2)

if __name__=='__main__':main()
