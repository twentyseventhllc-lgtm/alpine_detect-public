import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pickle
from PIL import Image,ImageDraw,ImageFont
import glob
D=pickle.load(open(S+"/search/own/fin_back.pkl","rb")); R={k:(e,n) for k,e,n in pickle.load(open(S+"/search/own/fin_path.pkl","rb"))}; a=np.load(S+"/search/own/fin80.npy").astype(np.float32)
F=next((f for f in glob.glob("/usr/share/fonts/**/DejaVuSans.ttf",recursive=True)),None); ft=lambda s:ImageFont.truetype(F,s) if F else ImageFont.load_default(s)
PX=620
def rgb(k,size):
    img,v,r,E0,N1=D[k]; e,n=R[k]; q=PX/size; M=np.float32([[r*q,0,(E0-(e-size/2))*q],[0,r*q,((n+size/2)-N1)*q]]); x=cv2.warpAffine(img[...,:3],M,(PX,PX),flags=cv2.INTER_CUBIC).astype(np.float32); cx,cy=int((e-E0)/r),int((N1-n)/r); g=np.median(img[cy-150:cy+150,cx-150:cx+150,:3].reshape(-1,3).astype(np.float32),0); g=g*.55+g.mean()*.45; return (np.clip((x/g-.25)/1.55,0,1)**.8*255).astype(np.uint8)
def ir(size):
    E,N=R["kry-2025-09-18t11020000"]; r=.1; E0,N1=2654786.5,1155312.2; g=np.median(a.reshape(-1,4),0); c=np.dstack([a[...,0]/g[0],a[...,1]/g[1],a[...,2]/g[2]]); q=PX/size; M=np.float32([[r*q,0,(E0-(E-size/2))*q],[0,r*q,((N+size/2)-N1)*q]]); return (np.clip((cv2.warpAffine(c,M,(PX,PX),flags=cv2.INTER_CUBIC)-.2)/2.1,0,1)**.8*255).astype(np.uint8)
k5,k4="kry-2025-09-18t11020000","kry-2024-08-22t08420000"
P=[(rgb(k5,16),16,"18 Sept 2025","colour, 16 m wide",5),(rgb(k5,5),5,"18 Sept 2025","close, 5 m wide",1),(ir(5),5,"18 Sept 2025","infrared: cloth and plants glow",1),(rgb(k4,16),16,"22 Aug 2024","same piece of ice: nothing there yet",5)]
W=Image.new("RGB",(PX*2+30,(PX+58)*2+70),(255,255,255)); d=ImageDraw.Draw(W); d.text((12,14),"Finsteraar glacier (Bern), unexplained thing, about 1 m wide",font=ft(28),fill=(20,20,20))
for i,(im,size,t1,t2,b) in enumerate(P):
    x=10+(i%2)*(PX+10); y=64+(i//2)*(PX+58); d.text((x+2,y+6),t1+" – "+t2,font=ft(22),fill=(20,20,20)); q=Image.fromarray(im); e=ImageDraw.Draw(q); p=PX/size; c=PX/2; r=1.0*p if size==16 else .85*p; e.ellipse((c-r,c-r,c+r,c+r),outline=(255,0,255),width=3); e.rectangle((14,PX-46,30+b*p+90,PX-10),fill=(0,0,0)); e.line((22,PX-20,22+b*p,PX-20),fill=(255,255,255),width=5); e.text((30+b*p,PX-42),f"{b} m",font=ft(22),fill=(255,255,255)); W.paste(q,(x,y+40))
W.save(S+"/search/own/finsteraar_2025.jpg",quality=92); print(W.size,F)
