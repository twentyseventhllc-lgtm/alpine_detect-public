"""Is the yellow object flush with the rock (a coating) or does it stand out (a bag, a tarp)? Two laser scans, 17 to 20 points per m2."""
import numpy as np
S="/data/glacier_work"; E,N=2670613.09,1169590.04; az=np.radians(68.85); u=np.array([np.sin(az),np.cos(az)]); v=np.array([-u[1],u[0]])   # along, across (left of along = NNW)
for d,thr in (("trift2021",105),("trift2023",10)):
    p=np.load(f"{S}/lidar/{d}.npy"); q=p[:,:2]-[E,N]; a=q@u; c=q@v; r=np.hypot(a,c); inten=p[:,3]
    m=(abs(a)<3)&(abs(c)<2.5); print("==",d,"points within 3 x 2.5 m:",m.sum()," points per flight line/time:",len(np.unique(np.round(p[m,7],0))))
    # intensity by distance from the object's long axis
    in_obj=(abs(a)<0.55)&(abs(c)<0.25); near=(r<2.5)&~((abs(a)<0.8)&(abs(c)<0.5))
    print("  on the object:",in_obj.sum(),"points, intensity",np.sort(inten[in_obj]).astype(int),"| around, 10/50/90 %:",np.percentile(inten[near],[10,50,90]).round(0))
    # map of intensity: median in 0.25 m cells, rows from +c (NNW, down slope) to -c, columns along
    for name,val in (("intensity",inten),("height above 2338",p[:,2]-2338)):
        print("  "+name+" (rows: across from +1.5 to -1.5 m; columns: along from -2 to 2 m; 0.25 m cells)")
        for cc in np.arange(1.375,-1.5,-.25):
            row=[]
            for aa in np.arange(-1.875,2,.25):
                k=(abs(a-aa)<.125)&(abs(c-cc)<.125); row.append(f"{np.median(val[k]):6.0f}" if name=="intensity" and k.any() else f"{np.median(val[k]):6.2f}" if k.any() else "     .")
            print("   ",f"{cc:5.2f}","".join(row))
