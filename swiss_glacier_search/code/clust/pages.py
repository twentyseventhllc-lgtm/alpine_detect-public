"""pages.py LIST.csv PREFIX PER_PAGE COLS : compact sheets of groups (natural 5 m | strong 5 m | infrared as red 5 m | natural 16 m), windows from win.db"""
import sys,sqlite3,numpy as np,pandas as pd,cv2; from sheet import load,order,tiles
L=pd.read_csv(sys.argv[1]); pre=sys.argv[2]; per=int(sys.argv[3]); cols=int(sys.argv[4]); Z=int(sys.argv[5]) if len(sys.argv)>5 else 150; c=sqlite3.connect("file:/data/glacier_work/search/clust/win.db?mode=ro",uri=True); n=0
for p in range(0,len(L),per):
    R=[]
    for i,r in enumerate(L.iloc[p:p+per].itertuples()):
        w=load(c,r.k_)
        if w is None: R.append(np.zeros((Z+3,4*(Z+3),3),np.uint8)); continue
        a,E0,N1,res=w; a=order(a,r.flight); T=np.hstack([np.pad(t,((0,3),(0,3),(0,0))) for t in tiles(a,E0,N1,res,r.E,r.N,Z=Z)]).copy(); cv2.putText(T,str(p+i),(3,13),0,.45,(255,0,255),1,cv2.LINE_AA); T[:,-3:]=(255,255,0); R.append(T)
    while len(R)%cols: R.append(np.zeros_like(R[0]))
    im=np.vstack([np.hstack(R[i:i+cols]) for i in range(0,len(R),cols)]); f=f"{pre}{n:02d}.jpg"; cv2.imwrite(f,im[...,::-1],[1,90]); n+=1
print(n,"pages",im.shape)
