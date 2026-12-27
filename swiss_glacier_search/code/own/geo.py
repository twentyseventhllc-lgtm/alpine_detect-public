# geo.py NAME ... : coordinates (LV95) of a place name from the open swisstopo name search
import sys,json,urllib.request,urllib.parse
for n in sys.argv[1:]:
    u="https://api3.geo.admin.ch/rest/services/api/SearchServer?"+urllib.parse.urlencode(dict(searchText=n,type="locations",origins="gazetteer",sr=2056,limit=6))
    for r in json.load(urllib.request.urlopen(u,timeout=30))["results"]:
        a=r["attrs"]; print(n,"|",a["label"].replace("<b>","").replace("</b>","").replace("<i>","").replace("</i>","")[:70],"| E %.0f N %.0f"%(a["y"],a["x"]))
