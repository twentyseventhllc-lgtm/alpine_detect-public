import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,urllib.request as u,urllib.parse as q; from icenow import on
E,N=2654826.5,1155272.1
def wms(layer,s,px):
    p=dict(SERVICE="WMS",VERSION="1.3.0",REQUEST="GetMap",LAYERS=layer,CRS="EPSG:2056",BBOX=f"{E-s/2},{N-s/2},{E+s/2},{N+s/2}",WIDTH=px,HEIGHT=px,FORMAT="image/jpeg",STYLES=""); b=u.urlopen(u.Request("https://wms.geo.admin.ch/?"+q.urlencode(p),headers={"User-Agent":"python-client"}),timeout=60).read(); return cv2.imdecode(np.frombuffer(b,np.uint8),1)
A=[]
for layer,s,b in (("ch.swisstopo.swissimage",3000,500),("ch.swisstopo.pixelkarte-farbe",8000,1000)):
    a=wms(layer,s,760); p=760/s; cv2.circle(a,(380,380),9,(255,0,255),2); r=(int(380+55.1*p),int(380+245.3*p)); cv2.circle(a,r,6,(255,255,0),2); cv2.line(a,(12,748),(12+int(b*p),748),(0,255,255),3); cv2.putText(a,"%d m"%b,(18+int(b*p),752),0,.5,(0,0,255),1,cv2.LINE_AA); A.append(a)
cv2.imwrite(S+"/search/own/fin_wide.jpg",np.hstack(A),[cv2.IMWRITE_JPEG_QUALITY,90])
for a in range(0,360,30):
    x=np.arange(0,2500,10.); m=on(E+x*np.sin(np.radians(a)),N+x*np.cos(np.radians(a)),0); i=np.nonzero(~m)[0]; print("direction %3d: edge of the ice after %s m"%(a,x[i[0]] if len(i) else ">2490"))
