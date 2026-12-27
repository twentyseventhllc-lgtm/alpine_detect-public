"""t14_edges.py: are painted things sharper or cleaner than natural ones? For every dark or bright small thing: steepest grey step per 10 cm pixel divided by its contrast against the ring (1 / width of the edge), for painted remains, painted harmless things and natural small things (strongest false places of the network on real photos)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); from std import *; import cv2,cache,fastread,pandas as pd; cache.use(O+"/store_test.db"); fastread.pool(3)
yy,xx=np.mgrid[-24:25,-24:25]; D=np.hypot(yy,xx)
def edge(a,off=None):
    """a = 49x49 crop, thing in the middle -> contrast, steepness, noise of the ring"""
    g=a.astype(np.float32).mean(2); ring=(D>16); m=np.median(g[ring]); sd=1.4826*np.median(np.abs(g[ring]-m)); c=g[D<7]; k=np.argmax(np.abs(c-m)); C=abs(c[k]-m); gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)/8; gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)/8; G=np.hypot(gy,gx)[D<11].max(); lap=np.abs(cv2.Laplacian(cv2.GaussianBlur(g,(0,0),.7),cv2.CV_32F))[D<9].max(); return C,G/max(C,1),lap/max(C,1),sd
R=[]
T=pd.read_csv(O+"/test25.csv")
for w,g in list(T.groupby("id")):
    a=cv2.imread(f"{O}/test25/{w}.png")[...,::-1]; a=cv2.copyMakeBorder(a,24,24,24,24,cv2.BORDER_REFLECT)
    for r in g.itertuples(): R.append(("painted "+r.what,r.year25,*edge(a[int(r.row):int(r.row)+49,int(r.col):int(r.col)+49])))
A=pd.read_csv(O+"/out/c_k1w_a.csv").sort_values("z",ascending=False)[:1400]
for r in A.itertuples():
    e,n=np.floor(r.x*10)/10,np.floor(r.y*10)/10; a,v,_=read(e-2.4,n-2.4,e+2.5,n+2.5,0,int(r.year),3); R.append(("natural",r.year,*edge(a)))
Q=pd.DataFrame(R,columns="what,year,C,steep,lap,noise".split(",")); Q.to_csv(O+"/out/edges.csv",index=False); Q["class"]=pd.cut(Q.C,[15,30,50,80,120,255])
print(Q.groupby(["class","what"],observed=True)[["steep","lap","noise"]].median().round(3).join(Q.groupby(["class","what"],observed=True).size().rename("n")).to_string())
