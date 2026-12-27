import os; os.environ.update(OMP_NUM_THREADS="1")
import sys,json,math; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/sonde"]; sys.dont_write_bytecode=True
import cv2; cv2.setNumThreads(1); import numpy as np,fastread; from track import track,T
from PIL import Image,ImageDraw,ImageFont
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; F=next(k for k in K if k.startswith("kry-2024-08-22t0856")); U=K[F]["rgb"]
font=lambda s:ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",s) if os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") else ImageFont.load_default(s)
def mosaic(E0,N0,E1,N1,ppm):
    W,H=int((E1-E0)*ppm),int((N1-N0)*ppm); out=np.full((H,W,3),235,np.uint8); st=150.
    for e in np.arange(E0,E1,st):
        for n in np.arange(N0,N1,st):
            e1,n1=min(e+st,E1),min(n+st,N1); d=fastread.read(U,e,n,e1,n1,conns=4); a=d["img"][...,:3].copy(); a[~d["valid"]]=235; x0,x1,y0,y1=round((e-E0)*ppm),round((e1-E0)*ppm),round((N1-n1)*ppm),round((N1-n)*ppm); out[y0:y1,x0:x1]=cv2.resize(a,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA if d["res"]*ppm<1 else cv2.INTER_CUBIC)
    return Image.fromarray(out)
RED=(2656000.07,1159405.15); WH=(2656003.10,1159385.15)
E0,E1,N0,N1=2655380.,2656280.,1159080.,1159980.; k=1.2; A=mosaic(E0,N0,E1,N1,k); D=ImageDraw.Draw(A); xy=lambda e,n:((e-E0)*k,(N1-n)*k); P={}
for q in track("U3320741"):
    if q.get("lat") is not None and q["datetime"][:19]>="2024-02-15T13:14:20": P.setdefault(q["datetime"][:19],q)
Q=[(t,*T.transform(P[t]["lon"],P[t]["lat"]),P[t]["alt"]) for t in sorted(P)]; L=[xy(e,n) for _,e,n,_ in Q]; D.line(L,fill=(0,0,0),width=9); D.line(L,fill=(255,225,0),width=5)
for i in (0,len(Q)//2,len(Q)-1): t,e,n,z=Q[i]; x,y=xy(e,n); D.ellipse((x-8,y-8,x+8,y+8),fill=(255,225,0),outline=(0,0,0),width=2); s=f"{t[11:16]} UTC, {z:.0f} m"; b=D.textbbox((x+14,y-30),s,font=font(24)); D.rectangle((b[0]-4,b[1]-3,b[2]+4,b[3]+3),fill=(255,255,255)); D.text((x+14,y-30),s,fill=(0,0,0),font=font(24))
x,y=xy(*RED); D.ellipse((x-22,y-22,x+22,y+22),outline=(255,0,0),width=5); b=D.textbbox((x-60,y+30),"red thing (ice at 2406 m)",font=font(24)); D.rectangle((b[0]-4,b[1]-3,b[2]+4,b[3]+3),fill=(255,255,255)); D.text((x-60,y+30),"red thing (ice at 2406 m)",fill=(200,0,0),font=font(24)); D.line((40,A.height-40,40+100*k,A.height-40),fill=(255,255,255),width=10); D.line((40,A.height-40,40+100*k,A.height-40),fill=(0,0,0),width=5); D.text((40,A.height-80),"100 m",fill=(255,255,255),font=font(28),stroke_width=3,stroke_fill=(0,0,0))
c=(2656001.5,1159395.); h=15.; ppm=A.height/(2*h); B=mosaic(c[0]-h,c[1]-h,c[0]+h,c[1]+h,ppm); D=ImageDraw.Draw(B)
for (e,n),s,col in ((RED,"red thing",(255,0,0)),(WH,"white thing, 20 m away",(255,255,255))):
    x,y=(e-c[0]+h)*ppm,(c[1]+h-n)*ppm; D.ellipse((x-34,y-34,x+34,y+34),outline=col,width=4); D.text((x+42,y-16),s,fill=col,font=font(28),stroke_width=4,stroke_fill=(0,0,0))
D.line((40,B.height-40,40+5*ppm,B.height-40),fill=(255,255,255),width=10); D.line((40,B.height-40,40+5*ppm,B.height-40),fill=(0,0,0),width=5); D.text((40,B.height-80),"5 m",fill=(255,255,255),font=font(28),stroke_width=3,stroke_fill=(0,0,0))
C=Image.new("RGB",(A.width+B.width+20,A.height+100),(255,255,255)); C.paste(A,(0,100)); C.paste(B,(A.width+20,100)); D=ImageDraw.Draw(C); D.text((10,8),"Last radio signals of the weather balloon sonde U3320741,",fill=(0,0,0),font=font(30)); D.text((10,48),"15 February 2024 (yellow), on the photo of 22 August 2024",fill=(0,0,0),font=font(30)); D.text((A.width+30,8),"The same photo, 30 m wide:",fill=(0,0,0),font=font(30)); D.text((A.width+30,48),"red and white thing, both only on this photo",fill=(0,0,0),font=font(30)); C.save("pic/unteraar_balloon.jpg",quality=92); print(C.size)
