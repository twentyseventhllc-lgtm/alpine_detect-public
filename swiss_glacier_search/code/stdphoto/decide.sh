# compares 10 cm pixels (a) with the 20 cm overview (b) with the network of round 1, first look opened wide so that the second look decides
S=/data/glacier_work; O=$S/search/stdphoto; M=$S/search/net/model; P="$S/cenv/bin/python -u -W ignore"; cd $O
$P -c "
import sys; sys.path.insert(0,'$O'); from look2 import join; join('$M/w/r3.pt','$O/w/k1.pt','$O/w/k1w.pt',-2.2,-1.0)"
$P measure25.py w/k1w.pt a every=3 > d_a.log 2>&1 &
$P measure25.py w/k1w.pt b every=3 > d_b.log 2>&1 &
$P cells25.py w/k1w.pt a part=new n=110 lo=-2 > d_ca.log 2>&1
wait %1 %2 2>/dev/null
$P cells25.py w/k1w.pt b part=new n=110 lo=-2 > d_cb.log 2>&1
echo READY
