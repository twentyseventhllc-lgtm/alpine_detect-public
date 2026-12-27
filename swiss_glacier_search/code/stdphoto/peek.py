"""peek.py: how sharp are the countrywide photos on glaciers? crops of 24 m at 3 places, years found by the catalogue; plus spectrum energy near the 10 cm limit"""
import json,urllib.request,rasterio,numpy as np,cv2; from rasterio.windows import from_bounds
P=[(2645300,1144600,"Aletsch"),(2624977,1089825,"Breithorn"),(2656000,1159405,"Unteraar"),(2801784,1193032,"Silvretta")]
R=[]
def items(E,N):
    # LV95 -> WGS84 approx
    y,x=(E-2600000)/1e6,(N-1200000)/1e6; lon=(2.6779094+4.728982*y+.791484*y*x+.1306*y*x*x-.0436*y**3)*100/36; lat=(16.9023892+3.238272*x-.270978*y*y-.002528*x*x-.0447*y*y*x-.0140*x**3)*100/36
    u=f"https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissimage-dop10/items?bbox={lon-1e-5},{lat-1e-5},{lon+1e-5},{lat+1e-5}&limit=20"; d=json.load(urllib.request.urlopen(u,timeout=60)); return [(f["id"],[a["href"] for k,a in f["assets"].items() if "_0.1_" in k][0]) for f in d["features"] if f["id"].endswith(f"_{int(E//1000)}-{int(N//1000)}")]
for E,N,n in P:
    T=[]
    for i,h in items(E,N):
        with rasterio.open(h) as s: a=s.read([1,2,3],window=from_bounds(E-12,N-12,E+12,N+12,s.transform),boundless=True,fill_value=0).transpose(1,2,0)
        g=a.astype(np.float32).mean(2); g=g-g.mean(); F=np.abs(np.fft.fftshift(np.fft.fft2(g*np.hanning(g.shape[0])[:,None]*np.hanning(g.shape[1]))))**2; q=np.hypot(*np.meshgrid(np.fft.fftshift(np.fft.fftfreq(g.shape[1])),np.fft.fftshift(np.fft.fftfreq(g.shape[0])))); e=[F[(q>=l)&(q<h2)].mean() for l,h2 in ((.02,.06),(.1,.15),(.2,.25),(.3,.4),(.4,.5))]; print(n,i,a.shape,"energy by frequency (cycles/pixel .02-.06,.1-.15,.2-.25,.3-.4,.4-.5) relative",[f"{x/e[0]:.1e}" for x in e])
        lo,hi=np.percentile(a[a.max(2)>0],[1,99.5]) if (a.max(2)>0).any() else (0,255); b=(np.clip((a.astype(np.float32)-lo)/max(hi-lo,1),0,1)*255).astype(np.uint8)[...,::-1].copy(); b=cv2.resize(b,(440,440),interpolation=cv2.INTER_CUBIC); cv2.putText(b,f"{n} {i[16:20]}",(6,18),0,.5,(0,0,0),3); cv2.putText(b,f"{n} {i[16:20]}",(6,18),0,.5,(255,255,255),1); T.append(b)
    R.append(np.hstack((T+[np.zeros((440,440,3),np.uint8)]*4)[:4]))
cv2.imwrite("peek.jpg",np.vstack(R),[1,85])
