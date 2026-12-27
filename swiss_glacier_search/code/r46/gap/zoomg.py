"""zoomg.py PAGE INDEX [PAGE INDEX ...] out=FILE.jpg : up to 4 things larger: natural 3 m | strong colours 3 m | infrared as red 3 m (without infrared: colour only) | natural 9 m"""
import sys; from pages import *
a=[x for x in sys.argv[1:] if "=" not in x]; o=dict(x.split("=",1) for x in sys.argv[1:] if "=" in x)["out"]; Q=pd.read_csv(G+"key_private.csv").set_index(["page","index"]); L=[]
for p,i in list(zip(a[::2],a[1::2]))[:4]: q=Q.loc[(int(p),int(i))]; L.append(row(window(q),q.E,q.N,f"{p}-{i}",430,(3,9)))
cv2.imwrite(o,np.vstack(L)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,88]); print(o)
