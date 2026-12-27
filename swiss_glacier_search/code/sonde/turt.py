import sys; sys.path.insert(0,"."); from see import *
R=[]
for E,N in ((2619337.9,1101330.71),(2619382.52,1101406.44),(2619898.8,1100607.84)):
    R.append(np.hstack([crop("2022-07-15t080",E,N,s,330,f"{E:.0f}/{N:.0f} {s} m",cross=s>6) for s in (5,16,60)]))
cv2.imwrite("pic/turt.jpg",np.vstack(R)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
