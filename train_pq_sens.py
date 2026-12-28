"""Fit sensitivity-weighted dim4 vector books for Nano routed experts."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from doit_dt.format import LAYERS, PER_LAYER, STRIDE, expert_offset
from doit_dt.reader import Part
from train_codebooks import MX
from vector_lab import kmeans, evaluate

ROOT=Path(__file__).resolve().parent
NATIVE=ROOT.parent/'NemoChonk-Nano-95B-A7B-Preview-DT-Native'
N=4096*768
S=np.load(ROOT/'.runtime/v2/sensitivity.npz')
COUNTS=S['counts']; PROB=S['prob_sum']; XE=S['x_energy']; HE=S['h_energy']; DE=S['d_energy']
UP=np.load(ROOT/'.runtime/v2/up_col.npy')


def decode_full(part, slot, proj):
    base=expert_offset(slot)+proj*(STRIDE//2)
    rows,cols=(4096,768) if proj==0 else (768,4096)
    n=rows*cols
    part.fp.seek(base)
    raw=np.frombuffer(part.fp.read(n//2),np.uint8)
    part.fp.seek(base+n//2)
    sc=np.frombuffer(part.fp.read(n//32),np.uint8)
    codes=np.empty(n,np.uint8)
    codes[::2]=raw&15
    codes[1::2]=raw>>4
    return MX[:8][codes&7].astype(np.float32).reshape(rows,cols), sc


def choose_experts(k, seed, top, random):
    rng=np.random.default_rng(seed+k*97)
    ranked=np.argsort(-PROB[k])
    chosen=list(ranked[:top])
    pool=np.setdiff1d(np.arange(PER_LAYER),chosen)
    chosen+=list(rng.choice(pool,random,replace=False))
    return sorted(set(int(e) for e in chosen))


def collect(seed, experts_per_layer, blocks, top, beta, proj):
    rng=np.random.default_rng(seed+proj*311)
    xs=[]; bases=[]; senss=[]
    with Part(NATIVE,'experts') as p:
        for k,layer in enumerate(LAYERS):
            for e in choose_experts(k,seed,top,experts_per_layer-top):
                slot=k*PER_LAYER+e
                w1,sc1=decode_full(p,slot,0)
                w2,sc2=decode_full(p,slot,1)
                w2col=(w2*w2).sum(0)
                if proj==0:
                    mat,sc=w1,sc1
                    for bi in rng.choice(188,blocks,replace=False):
                        start=int(bi)*16384
                        gi=start+np.arange(4096,dtype=np.int64)*4
                        rows=gi//768; cols=gi%768
                        v=mat.reshape(-1)[gi[:,None]+np.arange(4)]
                        xe_g=XE[k,e][cols[:,None]+np.arange(4)].sum(1)
                        sens=xe_g*DE[k,e][rows]*w2col[rows]
                        base=np.exp2(2*(sc[gi//32].astype(np.float32)-120))
                        xs.append(v.astype(np.float32));bases.append(base);senss.append(sens.astype(np.float32))
                else:
                    mat,sc=w2,sc2
                    for bi in rng.choice(188,blocks,replace=False):
                        start=int(bi)*16384
                        gi=start+np.arange(4096,dtype=np.int64)*4
                        rows=gi//4096; cols=gi%4096
                        v=mat.reshape(-1)[gi[:,None]+np.arange(4)]
                        he_g=HE[k,e][cols[:,None]+np.arange(4)].sum(1)
                        sens=he_g*UP[k,rows]
                        base=np.exp2(2*(sc[gi//32].astype(np.float32)-120))
                        xs.append(v.astype(np.float32));bases.append(base);senss.append(sens.astype(np.float32))
    X=np.concatenate(xs); base=np.concatenate(bases); sens=np.concatenate(senss)
    mean=float(sens.mean())
    sn=np.minimum(sens/(mean+1e-20),20.0)
    W=base*(1.0+beta*sn)
    return X,W,base,sens


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bits',type=int,nargs='+',default=list(range(12)))
    ap.add_argument('--experts',type=int,default=12)
    ap.add_argument('--top',type=int,default=8)
    ap.add_argument('--blocks',type=int,default=2)
    ap.add_argument('--beta',type=float,default=3.0)
    ap.add_argument('--iters',type=int,default=25)
    ap.add_argument('--out',type=Path,default=ROOT/'doit_dt/nano_pq_books_sens.json')
    args=ap.parse_args()
    torch.set_num_threads(4)
    books={}
    for proj in (0,1):
        t=time.time()
        X,W,base,sens=collect(20261228,args.experts,args.blocks,args.top,args.beta,proj)
        print(f'proj{proj} samples {len(X)} effective weight ratio {W.sum()/base.sum():.3f} in {time.time()-t:.1f}s',flush=True)
        books[str(proj)]={}
        for bits in args.bits:
            t=time.time()
            if bits==0:
                c=np.average(X,axis=0,weights=W).astype(np.float32)[None,:]
            else:
                c=kmeans(X,W,1<<bits,20261228+bits+100*proj,iters=args.iters)
            # Held-out comparison against plain scale-weighted fit is reported separately.
            err=evaluate(X,W,c)
            books[str(proj)][str(bits)]=c.tolist()
            print(f'proj{proj} b{bits} K{1<<bits} sensitivity-weighted train mse {err:.6f} in {time.time()-t:.1f}s',flush=True)
    with args.out.open('w') as f:
        json.dump(books,f,separators=(',',':'))

if __name__=='__main__': main()
