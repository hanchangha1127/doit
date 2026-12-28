"""Train scale-weighted product vector codebooks (dim4) for Nano routed experts."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from doit_dt.reader import Part
from vector_lab import read_blocks, make_vectors, kmeans, evaluate

ROOT=Path(__file__).resolve().parent
NATIVE=ROOT.parent/'NemoChonk-Nano-95B-A7B-Preview-DT-Native'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bits',type=int,nargs='+',default=[0,1,2,3,4,5,6,7,8,9,10,11])
    ap.add_argument('--experts',type=int,default=10)
    ap.add_argument('--blocks',type=int,default=1)
    ap.add_argument('--iters',type=int,default=25)
    ap.add_argument('--out',type=Path,default=ROOT/'doit_dt/nano_pq_books.json')
    ap.add_argument('--seed',type=int,default=20261228)
    args=ap.parse_args()
    torch.set_num_threads(4)
    books={}
    with Part(NATIVE,'experts') as p:
        for proj in (0,1):
            codes,sc=read_blocks(p,args.seed+proj,args.experts,args.blocks,proj)
            X,W=make_vectors(codes,sc,4)
            n=len(X)//2
            Xt,Wt=X[:n],W[:n]
            Xv,Wv=X[n:],W[n:]
            books[str(proj)]={}
            for bits in args.bits:
                t=time.time()
                if bits==0:
                    c=np.average(Xt,axis=0,weights=Wt).astype(np.float32)[None,:]
                else:
                    c=kmeans(Xt,Wt,1<<bits,args.seed+bits+100*proj,iters=args.iters)
                err=evaluate(Xv,Wv,c)
                books[str(proj)][str(bits)]=c.tolist()
                print(f'proj{proj} b{bits} K{1<<bits} held-out weighted mse {err:.6f} in {time.time()-t:.1f}s',flush=True)
    with args.out.open('w') as f:
        json.dump(books,f,separators=(',',':'))

if __name__=='__main__': main()
