import sys; sys.path.insert(0,"."); from see import *; from PIL import Image,ImageDraw,ImageFont; import glob
sys.path.insert(0,S+"/search/review/r2_moves"); sys.path.insert(0,S+"/search")
A={"2023":[(2624993.24,1089847.49),(2624979.94,1089844.04),(2624997.43,1089833.19),(2624960.51,1089807.54)],"2024":[(2625033.4,1089879.6),(2625016.2,1089876.8)],"2025":[(2624976.97,1089825.3),(2625053.0,1089902.3),(2625033.5,1089879.6),(2625044.2,1089894.8)]}
fp=[f for f in glob.glob("/usr/share/fonts/**/*.ttf",recursive=True) if "DejaVuSans.ttf" in f or "LiberationSans-Regular" in f or "Inter" in f]; F=lambda s: ImageFont.truetype(fp[0],s) if fp else ImageFont.load_default(s)
def cut(f,e,n,w,p):
    g=p+80; return np.ascontiguousarray(crop(f,e,n,w*g/p,g,"",cross=False)[40:-40,40:-40])
C0=(2625012.,1089857.); W=130.; px=1040; m=cut("2025-09-06t104",*C0,W,px); im=Image.fromarray((m*.92).astype(np.uint8)); d=ImageDraw.Draw(im); K0=px/W; col={"2023":(255,90,70),"2024":(255,120,255),"2025":(0,240,255)}
P=lambda e,n:((e-C0[0]+W/2)*K0,(C0[1]+W/2-n)*K0)
for y,L in A.items():
    for i,(e,n) in enumerate(L):
        x,z=P(e,n); r=15+(4 if y=="2024" else 0); d.ellipse((x-r,z-r,x+r,z+r),outline=col[y],width=3)
x,z=P(*A["2025"][0]); d.text((x+22,z-12),"largest piece",font=F(22),fill=col["2025"],stroke_width=3,stroke_fill=(0,0,0))
d.rectangle((0,0,px,50),fill=(255,255,255)); d.text((12,10),"Breithorn glacier, Zermatt: photo of 6 Sep 2025, 130 m wide",font=F(24),fill=(0,0,0))
for i,(y,t) in enumerate((("2023","seen 21 Aug 2023"),("2024","seen 20 Aug 2024"),("2025","seen 6 Sep 2025"))): d.ellipse((16,66+i*36,40,90+i*36),outline=col[y],width=3); d.text((52,64+i*36),t,font=F(22),fill=col[y],stroke_width=3,stroke_fill=(0,0,0))
d.line((px-20-20*K0,px-24,px-20,px-24),fill=(255,255,0),width=5); d.text((px-20-20*K0,px-56),"20 m",font=F(22),fill=(255,255,0),stroke_width=3,stroke_fill=(0,0,0))
Q=[("2025-09-06t104",A["2025"][0],"largest piece, 6 Sep 2025"),("2025-09-06t104",A["2025"][1],"top right piece, 6 Sep 2025"),("2024-08-20t105",A["2024"][0],"piece of 20 Aug 2024"),("2023-08-21t090",A["2023"][1],"piece of 21 Aug 2023")]
import math; a=math.radians(41); x0,z0=820,900; x1,z1=x0+90*math.sin(a),z0-90*math.cos(a); d.line((x0,z0,x1,z1),fill=(255,255,255),width=5)
for b in (a+2.6,a-2.6): d.line((x1,z1,x1+26*math.sin(b),z1-26*math.cos(b)),fill=(255,255,255),width=5)
d.text((x0-150,z0+6),"ice moves this way",font=F(20),fill=(255,255,255),stroke_width=3,stroke_fill=(0,0,0))
S0=px//2; R=[]
for f,(e,n),t in Q:
    c=Image.fromarray(cut(f,e,n,4.,S0)); q=ImageDraw.Draw(c); q.rectangle((0,0,S0,38),fill=(255,255,255)); q.text((8,8),t+", 4 m wide",font=F(19),fill=(0,0,0)); q.line((S0-20-S0/4,S0-20,S0-20,S0-20),fill=(255,255,0),width=5); q.text((S0-20-S0/4,S0-50),"1 m",font=F(20),fill=(255,255,0),stroke_width=3,stroke_fill=(0,0,0)); R.append(np.array(c))
out=np.hstack([np.array(im),np.full((px,10,3),255,np.uint8),np.vstack([np.hstack(R[:2]),np.hstack(R[2:])])]); Image.fromarray(out).save("pic/breithorn_pieces.jpg",quality=93); print(out.shape)
