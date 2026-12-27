"""the grey, infrared-bright things of 6 Sep 2025 at the Breithorn: colour (10:40 camera), colour from the 4 band file (10:48), infrared composite, ratio"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import json, numpy as np, cv2
from kry import read
from kscan import rgb8
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def lab(im,t): cv2.rectangle(im,(0,0),(im.shape[1],22),(255,255,255),-1); cv2.putText(im,t,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA); return im
def bar(im,size): m=int(im.shape[1]/size); cv2.line(im,(8,im.shape[0]-10),(8+m,im.shape[0]-10),(255,255,255),3); cv2.line(im,(8,im.shape[0]-10),(8+m,im.shape[0]-10),(0,0,0),1); return im
def panels(E,N,size,px=520):
    a=K["kry-2025-09-06t10400000"]; b=K["kry-2025-09-06t10480000"]; out=[]
    d=read(a["rgb"],E-size/2,N-size/2,E+size/2,N+size/2); im=d["img"][...,:3]; im=im if im.dtype==np.uint8 else rgb8(a,d)
    out.append(bar(lab(cv2.resize(np.ascontiguousarray(im[...,::-1]),(px,px),interpolation=cv2.INTER_CUBIC),f"10:40 colour {E:.1f}/{N:.1f} {size} m"),size))
    for k,nm in ((a,"10:40"),(b,"10:48")):
        if not k["nrgb"] or k["nrgb"]=="None": continue
        d=read(k["nrgb"],E-size/2-8,N-size/2-8,E+size/2+8,N+size/2+8); x=d["img"].astype(np.float32); r=d["res"]; m=int(round(8/r))
        if not (x>0).any(): continue
        s=[np.percentile(x[...,i][x[...,i]>0],99.7) for i in range(x.shape[2])]; y=np.clip(x/np.array(s)*255,0,255).astype(np.uint8)
        c=y[m:-m,m:-m]
        if x.shape[2]>=4: out.append(bar(lab(cv2.resize(np.ascontiguousarray(c[...,[3,2,1]]),(px,px),interpolation=cv2.INTER_CUBIC),f"{nm} colour from the 4 band file"),size))
        out.append(bar(lab(cv2.resize(np.ascontiguousarray(c[...,[2,1,0]]),(px,px),interpolation=cv2.INTER_CUBIC),f"{nm} infrared shown as red"),size))
        q=x[...,0]/np.maximum((x[...,1]+x[...,2])/2,1); g=cv2.GaussianBlur(q,(0,0),.8); med=np.median(g[m:-m,m:-m]); rel=g/med
        h=np.clip((rel[m:-m,m:-m]-.7)/1.3*255,0,255).astype(np.uint8); out.append(bar(lab(cv2.resize(cv2.applyColorMap(h,cv2.COLORMAP_TURBO),(px,px),interpolation=cv2.INTER_CUBIC),f"{nm} infrared / visible (blue 0.7, red 2.0 x ground)"),size))
        print(nm,E,N,size,"bands",x.shape[2],"max ratio in the middle 2 m:",round(float(rel[rel.shape[0]//2-10:rel.shape[0]//2+10,rel.shape[1]//2-10:rel.shape[1]//2+10].max()),2))
    return np.hstack(out)
if __name__=="__main__":
    R=[panels(2625060.5,1089904.2,5),panels(2625060.5,1089904.2,14),panels(2625015.9,1089859.6,5),panels(2624977.0,1089825.3,5),panels(2625033.5,1089879.6,5)]
    w=max(r.shape[1] for r in R); R=[cv2.copyMakeBorder(r,0,0,0,w-r.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for r in R]
    cv2.imwrite(S+"/search/look/brz_grey.jpg",np.vstack(R),[cv2.IMWRITE_JPEG_QUALITY,92]); print(np.vstack(R).shape)
