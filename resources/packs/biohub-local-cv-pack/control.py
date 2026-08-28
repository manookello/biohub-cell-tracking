import json, os, time
from pathlib import Path
import numpy as np
import polars as pl
import blosc2
from scipy.ndimage import uniform_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
import tracksdata as td

from tracking_cellmot.metrics import evaluate, node_recall, per_sample_metrics, summarise
SCALE=(1.625,0.40625,0.40625); DS=2; SMOOTH=3; DENY={"44b6_0113de3b","44b6_0b24845f","6bba_05b6850b","6bba_05db0fb1"}
TRAIN=next(Path(dp)/'train' for dp,dn,fn in os.walk('/kaggle/input') if 'train' in dn and 'test' in dn)
GraphCls=td.graph.IndexedRXGraph
def graph(nodes,edges):
    g=GraphCls()
    for k in ('t','z','y','x'): g.add_node_attr_key(k,pl.Int64)
    ids=g.bulk_add_nodes(nodes)
    for i,j in edges: g.add_edge(int(ids[i]),int(ids[j]),{})
    return g
def frame(name,t):
    z=TRAIN/f'{name}.zarr'; m=json.loads((z/'0'/'zarr.json').read_text()); shape=tuple(m['shape']); dtype=np.dtype(m['data_type'])
    p=z/'0'/'c'/str(t)/'0'/'0'/'0'
    return np.frombuffer(blosc2.decompress(p.read_bytes()),dtype=dtype).reshape(shape[1:])
def meta(name): return json.loads((TRAIN/f'{name}.zarr'/'0'/'zarr.json').read_text())
def gt(name):
    x=GraphCls.from_geff(TRAIN/f'{name}.geff'); return x[0] if isinstance(x,tuple) else x
def total(name): return float(json.loads((TRAIN/f'{name}.geff'/'zarr.json').read_text())['attributes']['geff']['extra']['estimated_number_of_nodes'])
def peaks(vol,n,refine=True):
    sub=vol[::DS,::DS,::DS].astype(np.float32); f=uniform_filter(sub,size=SMOOTH)
    z,y,x=np.nonzero(f==maximum_filter(f,size=(3,7,7)))
    if not len(z): return np.zeros((0,3))
    o=np.argsort(-f[z,y,x]); p=np.stack([z[o],y[o],x[o]],axis=1).astype(float)[:n]
    if refine:
        out=[]; Z,Y,X=f.shape
        for q in p:
            zz,yy,xx=np.meshgrid(np.arange(max(0,int(q[0])-1),min(Z,int(q[0])+2)),np.arange(max(0,int(q[1])-3),min(Y,int(q[1])+4)),np.arange(max(0,int(q[2])-3),min(X,int(q[2])+4)),indexing='ij')
            w=f[zz,yy,xx].astype(float); w-=w.min(); s=w.sum() or 1
            out.append([(w*zz).sum()/s,(w*yy).sum()/s,(w*xx).sum()/s])
        p=np.asarray(out)
    return p*DS
def link(per,gate):
    nodes=[]; edges=[]; prev=[]; prevp=None
    for t in sorted(per):
        cur=[]; curp=per[t]
        for q in curp: cur.append(len(nodes)); nodes.append({'t':int(t),'z':int(round(q[0])),'y':int(round(q[1])),'x':int(round(q[2]))})
        if prevp is not None and len(prevp) and len(curp):
            a=np.asarray(prevp)*SCALE; b=np.asarray(curp)*SCALE; d=np.sqrt(((a[:,None]-b[None,:])**2).sum(2)); ri,ci=linear_sum_assignment(d)
            for i,j in zip(ri,ci):
                if d[i,j]<=gate: edges.append((prev[i],cur[j]))
        prev,prevp=cur,curp
    return nodes,edges
def prune(nodes,edges):
    keep=sorted({i for e in edges for i in e}); rem={old:i for i,old in enumerate(keep)}
    return [nodes[i] for i in keep],[(rem[i],rem[j]) for i,j in edges]
def qvals(name):
    q=meta(name).get('attributes',{}).get('image_statistics',{}).get('quantiles',{}); keys=['0.0','0.001','0.01','0.1','0.9','0.99','0.999','1.0']
    return [float(q[k]) for k in keys] if all(k in q for k in keys) else None
def ridge(X,y,lam=1e-3):
    X=np.hstack([np.ones((len(X),1)),X]); A=X.T@X+lam*np.eye(X.shape[1]); A[0,0]-=lam; return np.linalg.solve(A,X.T@y)
names=sorted(p.stem for p in TRAIN.glob('*.geff') if p.stem not in DENY); by={p:[n for n in names if n.startswith(p+'_')] for p in ('44b6','6bba')}; predK={}; med={}
for p,ns in by.items():
    rec=[(n,qvals(n),total(n)) for n in ns if qvals(n) is not None]; X=np.log(np.array([r[1] for r in rec])); y=np.log(np.array([r[2] for r in rec])); med[p]=float(np.median([r[2] for r in rec])); vals=[]
    for i in range(len(rec)):
        mask=np.ones(len(rec),bool); mask[i]=False; vals.append(np.exp(np.r_[1.,X[i]]@ridge(X[mask],y[mask])))
    predK.update({r[0]:v for r,v in zip(rec,vals)})
rows={p:[] for p in by}; reference={"44b6":0.509090775,"6bba":0.587962181}
for p,ns in by.items():
    for name in ns:
        m=meta(name); nT=int(m['shape'][0]); k=int(np.clip(round(predK.get(name,med[p])/nT),8,1000)); per={t:peaks(frame(name,t),k+5,True)[:k] for t in range(nT)}; nd,ed=prune(*link(per,{'44b6':4.886,'6bba':7.877}[p])); g=graph(nd,ed); er=evaluate(g,gt(name),scale=SCALE,max_distance=7.0); rec=node_recall(g,gt(name)) if g.num_nodes() and g.num_edges() else 0.; rows[p].append(per_sample_metrics(er,total(name),rec)); print('CONTROL',p,name,'score',rows[p][-1]['score'],flush=True)
out={p:summarise(v) for p,v in rows.items()}; cv=(out['44b6']['score']+out['6bba']['score'])/2; report={'fold_A_44b6':out['44b6'],'fold_B_6bba':out['6bba'],'cv':cv,'reference':reference,'drift':{'A':abs(out['44b6']['score']-reference['44b6']),'B':abs(out['6bba']['score']-reference['6bba']),'cv':abs(cv-sum(reference.values())/2)}}
Path('/kaggle/working/control_cv_report.json').write_text(json.dumps(report,indent=2,default=str)); print('CONTROL_FOLD_A_44B6',out['44b6']['score']); print('CONTROL_FOLD_B_6BBA',out['6bba']['score']); print('CONTROL_EQUAL_WEIGHT_CV',cv); print('CONTROL_DRIFT',report['drift'])
