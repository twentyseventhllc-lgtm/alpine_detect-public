# choose.sh: k3 alone or the mean of the weights of k2 and k3? Same painted things (every third window) and the same 72 test cells for both
S=/data/glacier_work; O=$S/search/stdphoto; M=$S/search/net/model; P="$S/cenv/bin/python -u -W ignore"; cd $O
$P -c "
import sys,torch,os; sys.path.insert(0,'$O'); from look2 import join
a,b=[torch.load('$O/w/'+x+'.pt',weights_only=False) for x in ('k2','k3')]; c=dict(b); c['ema']={k:((a['ema'][k].float()+b['ema'][k].float())/2).to(v.dtype) if v.dtype.is_floating_point else v for k,v in b['ema'].items()}; c['args']=['mean of k2 and k3']; torch.save(c,'$O/w/k23.pt')
join('$M/w/r3.pt','$O/w/k3.pt','$O/w/f3.pt',-0.8,-0.57); join('$M/w/r3.pt','$O/w/k23.pt','$O/w/f23.pt',-0.8,-0.57); join('$M/w/r3.pt','$O/w/k2.pt','$O/w/f2.pt',-0.8,-0.57)"
(for t in f3 f23 f2; do $P measure25.py w/$t.pt a every=3 > ch_w_$t.log 2>&1; done) &
(for t in f3 f2; do $P cells25.py w/$t.pt a part=new n=72 lo=-2 > ch_c_$t.log 2>&1; done) &
$P cells25.py w/f23.pt a part=new n=72 lo=-2 > ch_c_f23.log 2>&1
wait
echo READY
