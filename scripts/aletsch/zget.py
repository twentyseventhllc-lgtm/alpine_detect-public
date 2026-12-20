import json,struct,sys,urllib.request,pathlib,datetime,zlib
U,OUT,LED=sys.argv[1],pathlib.Path(sys.argv[2]),sys.argv[3]; OUT.mkdir(parents=True,exist_ok=True); L=json.load(open("ale/vzip.json")); N=765341
M=[l for l in L if ("/median/" in l[0] or l[0].endswith("Velocity/Info.txt")) and l[3]>0]; print([(l[0].split("/")[-1],l[2]) for l in M], sum(l[2] for l in M)/1e6,"Mo"); assert sum(l[2] for l in M)<9e6
for n,m,c,u,o in M:
    r=urllib.request.urlopen(urllib.request.Request(U,headers={"User-Agent":"python-range-reader","Range":f"bytes={o}-{o+30+len(n)+200+c}"}),timeout=120); assert r.status==206; d=r.read(); N+=len(d); a,b=struct.unpack("<HH",d[26:30]); x=d[30+a+b:30+a+b+c]; x=zlib.decompress(x,-15) if m==8 else x; assert len(x)==u; (OUT/pathlib.PurePosixPath(n).name).write_bytes(x)
open(LED,"a").write(f"eth_vitesses_tandemx_medianes_aletsch,{N},{datetime.datetime.now().isoformat(timespec='seconds')}\n"); print("lus",N)
