"""mean.py A.pt B.pt OUT.pt: mean of the weights of two versions of the same network (B trained on from A)"""
import sys,copy,time,torch; a,b=[torch.load(f,weights_only=False) for f in sys.argv[1:3]]; c=copy.deepcopy(b)
for k,v in c["ema"].items():
    if v.is_floating_point(): c["ema"][k]=.5*a["ema"][k]+.5*b["ema"][k]
c["args"]=["mean of "+" and ".join(sys.argv[1:3])]; c["net"]=c["ema"]; c["date"]=time.strftime("%Y-%m-%d %H:%M:%S"); torch.save(c,sys.argv[3])
