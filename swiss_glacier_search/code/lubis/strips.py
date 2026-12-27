"""strips.py E N [Y0 Y1] : swisstopo's flight strips (digital image strips and older single photos) that cover a place, from api3 identify: date, time, scale"""
import sys,json,urllib.request,urllib.parse
E,N=float(sys.argv[1]),float(sys.argv[2]); Y0,Y1=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (2015,2026)
for lay in ("ch.swisstopo.lubis-bildstreifen","ch.swisstopo.lubis-luftbilder_farbe","ch.swisstopo.lubis-luftbilder_infrarot","ch.swisstopo.lubis-luftbilder_digital"):
    q=dict(geometryType="esriGeometryPoint",geometry=f"{E},{N}",sr="2056",layers="all:"+lay,tolerance="0",mapExtent="0,0,100,100",imageDisplay="100,100,96",returnGeometry="false",lang="en",limit="50")
    try: d=json.load(urllib.request.urlopen("https://api3.geo.admin.ch/rest/services/all/MapServer/identify?"+urllib.parse.urlencode(q),timeout=30))
    except Exception as x: print(lay,repr(x)[:120]); continue
    R=[r.get("attributes",{})|dict(id=r.get("id")) for r in d.get("results",[])]; print(lay,len(R))
    for a in R[:50]:
        if any(str(y) in json.dumps(a) for y in range(Y0,Y1+1)): print("  ",{k:v for k,v in a.items() if v not in (None,"") and k not in ("contact_web","contact_email","contact","orientierung")})
