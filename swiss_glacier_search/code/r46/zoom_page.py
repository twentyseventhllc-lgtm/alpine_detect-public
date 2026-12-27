"""zoom_page.py SHEET: all 27 tiles of a contact sheet as compact zooms (colour 5 m | infrared 5 m, or colour strength doubled where there is no infrared picture | colour 25 m; 220 pixels each) on two pages: search/r46/zoom/page_SSS_0.jpg (tiles 0 to 13) and page_SSS_1.jpg (14 to 26). Works without network."""
from zoom import *
if __name__=="__main__":
    try: s=int(sys.argv[1])
    except Exception: sys.exit("use: zoom_page.py SHEET, for example zoom_page.py 12")
    os.makedirs(H+"zoom",exist_ok=True); P=[]; px=220
    for i in range(27):
        z=load(s,i)
        if z is None: continue
        t=strip(z,px,25); h=np.full((16,t.shape[1],3),255,np.uint8); v=z["info"]; cv2.putText(h,f"{s:03d}  tile {i}",(4,12),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1,cv2.LINE_AA); cv2.putText(h,f"{v[0]:.2f} m2, {v[1]:.1f} x {v[2]:.1f} m"+("" if z["ir"] else "   no infrared: colour doubled"),(px+6,12),cv2.FONT_HERSHEY_SIMPLEX,.36,(0,0,0),1,cv2.LINE_AA); P.append(cv2.copyMakeBorder(np.vstack([h,t]),1,1,2,2,cv2.BORDER_CONSTANT,value=(0,0,0)))
    if not P: sys.exit("no such sheet")
    for k in range(0,len(P),14):
        Q=P[k:k+14]
        while len(Q)%2: Q.append(np.full_like(P[0],255))
        f=f"{H}zoom/page_{s:03d}_{k//14}.jpg"; cv2.imwrite(f,np.vstack([np.hstack(Q[j:j+2]) for j in range(0,len(Q),2)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90]); print(f)
