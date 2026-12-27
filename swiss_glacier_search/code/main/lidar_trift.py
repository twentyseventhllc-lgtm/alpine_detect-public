import sys, numpy as np, laspy, rasterio
S="/data/glacier_work"; E,N=2670613.1,1169590.0
for d in ("trift2021","trift2023"):
    f=f"{S}/lidar/{d}/x/2670_1169.las"; out=[]
    with laspy.open(f) as r:
        print("==",d,r.header.point_count,"points, format",r.header.point_format.id,list(r.header.point_format.dimension_names)[:30],r.header.creation_date)
        for c in r.chunk_iterator(5_000_000):
            x,y=np.asarray(c.x),np.asarray(c.y); m=(abs(x-E)<15)&(abs(y-N)<15)
            if m.any(): out.append(np.c_[x[m],y[m],np.asarray(c.z)[m],np.asarray(c.intensity)[m],np.asarray(c.classification)[m],np.asarray(c.return_number)[m],np.asarray(c.number_of_returns)[m],np.asarray(c.gps_time)[m] if "gps_time" in r.header.point_format.dimension_names else np.zeros(m.sum())])
    p=np.vstack(out); np.save(f"{S}/lidar/{d}.npy",p); print(len(p),"points in 30 x 30 m:",round(len(p)/900,1),"per m2; intensity 5/50/95 %",np.percentile(p[:,3],[5,50,95]),"classes",dict(zip(*np.unique(p[:,4],return_counts=True))))
    q=p[np.hypot(p[:,0]-E,p[:,1]-N)<1.6]; q=q[np.argsort(np.hypot(q[:,0]-E,q[:,1]-N))]; print("nearest points: dE dN z intensity class return/returns")
    for a in q[:45]: print(f"  {a[0]-E:6.2f} {a[1]-N:6.2f} {a[2]:9.2f} {a[3]:7.0f} {a[4]:3.0f} {a[5]:.0f}/{a[6]:.0f}")
with rasterio.open(f"{S}/lidar/trift_dtm/dtm2024.tif") as r:
    w=r.window(E-10,N-10,E+10,N+10); z=r.read(1,window=w); print("terrain model 0.5 m, every second cell, rows from north to south (20 m)"); print(np.array2string(z[::2,::2],precision=1,suppress_small=True,max_line_width=250))
