"""stdsweep_y.py : the same search as stdsweep.py (same words on the command line), but on the photo of the year STD_Y of every tile (a tile without that year takes the nearest one). Used by after_best.sh with the lists dups/run_YEAR.csv (best other photo year of every never-flown square).
STD_Y=2022 S/cenv/bin/python -u -W ignore stdsweep_y.py 3 600 tag=std25b cells=dups/run_2022.csv"""
import os,sys; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); sys.dont_write_bytecode=True; Y=int(os.environ["STD_Y"])
import std
_orig=std.tiles; _c={}
def tiles():
    if not _c: _c.update({k:sorted(v,key=lambda q:(abs(q[0]-Y),-q[0]))[:1] for k,v in _orig().items() if v})
    return _c
std.tiles=tiles                                       # the workers import this file too (spawn), so they see the same list
import stdsweep
if __name__=="__main__": stdsweep.main()
