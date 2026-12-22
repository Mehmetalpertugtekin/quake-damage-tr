"""Zero-shot comparison across retrained seeds: D1 (5 seeds) and D4 (up to 4 seeds) on the Türkiye test half."""
import csv,collections,glob,numpy as np,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # the CSV files are next to this script
def agg(path):
    ni=fa=nd=tp=0; per={}
    for r in csv.DictReader(open(path)):
        if r['split']!='test': continue
        i=int(r['intact']); d=int(r['destroyed']); f=float(r['false_alarm_rate']); rc=float(r['recall']) if r['recall']!='nan' else 0
        ni+=i; fa+=f*i; nd+=d; tp+=rc*d; per[r['scene'][:12]]=(f,rc if d else float('nan'))
    return fa/ni,tp/nd,per
def auc(pos,neg):
    pos=np.array(pos); neg=np.array(neg)
    if len(pos)<10 or len(neg)<10: return float('nan')
    x=np.concatenate([pos,neg]); order=x.argsort(kind='mergesort'); xs=x[order]; r=np.empty(len(x)); i=0
    while i<len(xs):
        j=i
        while j+1<len(xs) and xs[j+1]==xs[i]: j+=1
        r[i:j+1]=(i+j)/2+1; i=j+1
    ranks=np.empty(len(x)); ranks[order]=r
    return (ranks[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
def wauc(path):
    d=collections.defaultdict(lambda:([],[]))
    for r in csv.DictReader(open(path)):
        if r['split']!='test' or r['gt']=='1': continue
        (d[r['scene'][:12]][0] if r['gt']=='2' else d[r['scene'][:12]][1]).append(float(r['p_destroyed']))
    num=den=0
    for sc,(p,n) in d.items():
        if len(p)>=10: num+=auc(p,n)*len(p); den+=len(p)
    return num/den, auc(*d['10300500D9F8'])
for arm in ('d1','d4'):
    print(f'\n{arm.upper()} retrains (zero-shot, test half)')
    fas=[];rcs=[];aus=[]
    for s in (42,43,44,45,46):
        sp=f'zeroshot_{arm}_s{s}_summary.csv'; rp=f'zeroshot_{arm}_s{s}_rows.csv'
        if not os.path.exists(sp): continue
        fa,rc,per=agg(sp); fas.append(fa); rcs.append(rc)
        if os.path.exists(rp):          # the per-building files are large and are not part of the pull request
            w,a9=wauc(rp); aus.append(w)
            print(f'  seed {s}: FA {fa:.3f} recall {rc:.3f} | 43.6 degrees FA {per["10300500D9F8"][0]:.3f} | weighted within-scene AUC {w:.3f} (43.6 degrees: {a9:.3f})')
        else:
            print(f'  seed {s}: FA {fa:.3f} recall {rc:.3f} | 43.6 degrees FA {per["10300500D9F8"][0]:.3f}')
    if fas: print(f'  n={len(fas)}  FA mean {np.mean(fas):.3f} range [{min(fas):.3f}, {max(fas):.3f}]  recall mean {np.mean(rcs):.3f} range [{min(rcs):.3f}, {max(rcs):.3f}]  ' + (f'AUC mean {np.mean(aus):.3f} range [{min(aus):.3f}, {max(aus):.3f}]' if aus else 'AUC needs the per-building files'))
print('\nauthor: D1 FA 0.377 recall 0.703 | D4 FA 0.162 recall 0.537')
