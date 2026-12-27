"""wms.py OUT.jpg PX "E,N,HALF,YEAR" ... : Swiss map service, SWISSIMAGE journey through time (older photos back to 1946): natural | strong colours, with the real flight year"""
import sys,urllib.request,json,numpy as np,cv2; Z=int(sys.argv[2]); R=[]
def get(u):
    for k in range(3):
        try: return urllib.request.urlopen(u,timeout=60).read()
        except Exception as e: x=e
    raise x
for a in sys.argv[3:]:
    E,N,h,y=a.split(",")[:4]; E,N,h,y=float(E),float(N),float(h),int(y); px=min(int(2*h/.1),2000)
    im=cv2.imdecode(np.frombuffer(get(f"https://wms.geo.admin.ch/?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS=ch.swisstopo.swissimage-product&STYLES=default&CRS=EPSG:2056&BBOX={E-h},{N-h},{E+h},{N+h}&WIDTH={px}&HEIGHT={px}&FORMAT=image/png&TIME={y}"),np.uint8),1)[...,::-1]
    try: q=json.loads(get(f"https://api3.geo.admin.ch/rest/services/all/MapServer/identify?geometry={E},{N}&geometryType=esriGeometryPoint&layers=all:ch.swisstopo.swissimage-product.metadata&mapExtent={E-500},{N-500},{E+500},{N+500}&imageDisplay=500,500,96&tolerance=0&returnGeometry=false&sr=2056&timeInstant={y}"))["results"]; m=q[0]["attributes"]; m=f"flown {m['flightyear']} {m['gsd']} {m['colormode']}"
    except Exception as e: m="?"
    f=im.astype(np.float32); w=f.reshape(-1,3); w=w[w.max(1)>4]; md=np.maximum(np.median(w,0),1) if len(w) else np.ones(3)*100; l=md.mean(); n=f/l*118*.35+f/md*118*.65; g=n.mean(2,keepdims=True); s=g+(n-g)*2.4; t=[]
    for z in (n,s):
        z=cv2.resize(np.clip(z,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC if px<Z else cv2.INTER_AREA)
        for k in range(0,int(2*h)+1,5 if h<=30 else 20 if h<=150 else 100): p=int(k/(2*h)*Z); cv2.line(z,(p,0),(p,7),(255,0,255),1); cv2.line(z,(0,p),(7,p),(255,0,255),1)
        t.append(cv2.copyMakeBorder(z,0,0,0,3,cv2.BORDER_CONSTANT))
    t=np.hstack(t); b=np.full((16,t.shape[1],3),235,np.uint8); cv2.putText(b,f"{E:.1f}/{N:.1f} {y} ({m})  {2*h:.0f} m",(3,12),0,.45,(0,0,0),1,cv2.LINE_AA); R.append(cv2.copyMakeBorder(np.vstack([b,t]),0,4,0,6,cv2.BORDER_CONSTANT)); print(a,m)
R+=[np.zeros_like(R[0])]*(len(R)%2); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(R[j:j+2]) for j in range(0,len(R),2)])[...,::-1],[1,91])
