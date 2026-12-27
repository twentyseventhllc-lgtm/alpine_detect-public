S="/data/glacier_work/search/score/colour/"
p=S+"nirsweep3.py"; s=open(p).read()
s=s.replace('''def jobs(year,mode,first):
    """cell -> list of (flight, file) to try, in this order"""''','''def jobs(year,mode,first,only=""):
    """cell -> list of (flight, file) to try, in this order; only = part of the flight's name, e.g. 2025-09-19"""''')
s=s.replace('''if not (k["id"].startswith("kry-"+year) and k[kind] and k["geometry"]): continue''','''if not (k["id"].startswith("kry-"+year) and only in k["id"] and k[kind] and k["geometry"]): continue''')
s=s.replace('''C=jobs(year,mode,opt.get("first","nrgb")); done={}''','''C=jobs(year,mode,opt.get("first","nrgb"),opt.get("only","")); done={}''')
s=s.replace("| cells=FILE.csv only these cells (e,n) |","| cells=FILE.csv only these cells (e,n) | only=2025-09-19 only flights with this in their name (a second look on another day; give it a tag of its own) |")
open(p,"w").write(s)
p=S+"t17_known_run.py"; s=open(p).read()
s=s.replace('RUN=[("2025","both","nrgb","kn25"),','RUN=[("2025","both","nrgb","kn25"),("2025","both","nrgb","kn25sep19"),').replace('"tag="+t,"cells="+c]','"tag="+t,"cells="+c]+(["only=2025-09-19"] if t.endswith("sep19") else [])').replace("{(int(e//200*200),int(n//200*200)) for e,n,yy in P.values() if yy==y}","{(int((e+d)//200*200),int(n//200*200)) for e,n,yy in P.values() if yy==y for d in (-3,3)}")
s=s.replace('''            if yy!=y: continue''','''            if yy!=y or (t.endswith("sep19") and "19 Sep" not in n): continue''')
open(p,"w").write(s)
