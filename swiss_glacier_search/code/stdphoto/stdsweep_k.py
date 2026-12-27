"""stdsweep_k.py : the same search as stdsweep.py (same words on the command line), but on the K-th newest photo of every tile (environment STD_K=2: second newest year, 3: third newest). Tiles with fewer photo years are left out (marked "none").
STD_K=2 S/cenv/bin/python -u -W ignore stdsweep_k.py 3 600 tag=std25k2"""
import os,sys; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); sys.dont_write_bytecode=True; K=int(os.environ["STD_K"])
import std
_orig=std.tiles; _c={}
def tiles():
    if not _c:
        for k,v in _orig().items():
            y=[]; w=[]
            for a in v:
                if a[0] not in y: y.append(a[0]); w.append(a)
            if len(w)>=K: _c[k]=w[K-1:]
    return _c
std.tiles=tiles                                       # the workers import this file too (spawn), so they see the same list
import stdsweep
if __name__=="__main__": stdsweep.main()
