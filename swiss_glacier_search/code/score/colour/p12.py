S="/data/glacier_work/search/score/colour/"; import os
p=S+"nirsweep3.py"; s=open(p).read()
a=s.index("        nonlocal n,err,stop; bad=[]"); b=s.index("        return bad\n")
s=s[:a]+'''        nonlocal n,err,stop; bad=[]; p=ProcessPoolExecutor(W); broken=False
        for i in range(0,len(J),W*6):
            if time.time()-t0>limit: print("stopped at the time limit;",len(J)-i,"cells left",flush=True); stop=True; break
            if broken: p.shutdown(wait=False,cancel_futures=True); p=ProcessPoolExecutor(W); broken=False; print("a worker had died: new workers",flush=True)
            Q={p.submit(work,(*j,conns)):j for j in J[i:i+W*6]}
            for z in as_completed(Q):
                try: e,nn,R,x,dt=z.result()
                except Exception as y: e,nn=Q[z][0]; R=None; x=f"{type(y).__name__} {y}"[:140]; broken=True
                if R is None: err+=1; bad.append(Q[z]); print("ERR",e,nn,x,flush=True); continue           # not marked as done: tried again
                n+=1
                for w,(fid,k,T,weak) in R.items(): table(T,w); table(weak,w+"_weak"); km[w]+=k; sp[w]+=len(T); H[w].write(f"{e} {nn} {fid} {k:.4f}\\n"); H[w].flush()
            if (i//(W*6))%10==0: print(time.strftime("%H:%M:%S"),label,n,"of",len(todo),"cells;"," ; ".join(f"{w} {km[w]:.1f} km2 {sp[w]} spots" for w in parts),";",err,"errors;",round(time.time()-t0),"s",flush=True)
        p.shutdown(wait=not broken,cancel_futures=True)
'''+s[b:]
open(p+".new","w").write(s); os.replace(p+".new",p)
