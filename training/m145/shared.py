"""Independent case definitions. Interventions do not change the set of corrupted rows."""
import numpy as np, json, time, math, os, hashlib
from pathlib import Path
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
DS=['banking77','clinc150']
CONDS=[('asymmetric',40),('instance',40),('symmetric',20),('asymmetric',20),('symmetric',40),('instance',20)]
STAGES=['pilot','m1','m4','m5','main','all']
def get(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,default=lambda a:a.item()),encoding='utf8')
    tmp.replace(p)
def hashfile(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def tasks(c):
    st=c['stage']
    if st=='pilot':
        for branch in ['train','map1','curve']:
            for ds in DS:yield branch,ds,'asymmetric',40,42
        return
    seeds=[42,52,62,72,82][:c['seeds']]
    for subset in [seeds[:3],seeds[3:]]:
        if st in ['all','m1','main']:
            for k,r in (CONDS[:2] if st=='main' else CONDS):
                for s in subset:
                    for d in DS:yield 'train',d,k,r,s
        if st in ['all','m4','main']:
            for v in (['orig'] if st=='m4' else [])+['two']+['map'+str(i) for i in range(1,c['maps']+1)]:
                for s in subset:
                    for d in DS:yield v,d,'asymmetric',40,s
        if st in ['all','m5','main']:
            for k,r in (CONDS if c['wide'] and st!='main' else CONDS[:2]):
                for s in subset:
                    for d in DS:yield 'curve',d,k,r,s
def base(job):return '_'.join(map(str,job[1:]))
def methods(job,c):
    _,ds,k,r,s=job
    arms=['CE','T','S','TSD']
    if (ds,k,r) in [('banking77','symmetric',20),('clinc150','asymmetric',40)]:
        arms+=['T_floor01','T_floor10','H_ratio','class_matched','T_permuted']
    return [(norm,a) for norm in (['window','pair'] if c['pair'] else ['window']) for a in arms]
def keys(job,c):
    k=base(job);tag=job[0]
    if tag=='train':return [k+'_orig']+[k+'_'+norm+'_'+a for norm,a in methods(job,c)]
    return [k+'_'+tag]
def header(job):
    tag,ds,kind,r,s=job
    return dict(dataset=ds,noise=kind,rate_pct=r,seed=s)
def cost(job,c):
    tag,ds,_,_,_=job
    n=14998 if ds=='clinc150' else (9002 if tag=='curve' else 10003)
    return math.ceil(n/16)*(10 if tag=='curve' else 3+(2*len(methods(job,c)) if tag=='train' else 0))
def arrays(ds):
    with np.load(ROOT/(ds+'.npz'),allow_pickle=False) as f: data=dict(f)
    if 'add_near' in data:
        idx=data['fit'];eligible=np.zeros(len(data['hard']),bool);eligible[idx]=True
        n=data['near'][idx];sim=data['sim'][idx];good=eligible[n]
        keep=np.arange(10)<good.sum(1)[:,None]
        nn=np.empty_like(n);w=np.empty_like(sim)
        nn[keep]=n[good];nn[~keep]=data['add_near']
        w[keep]=sim[good];w[~keep]=data['add_sim']
        assert eligible[nn].all()
        data.update(vnear=nn,vsim=w)
    return data
def labels(job,y,a):
    variant,ds,k,r,s=job
    z=a[f'{k}_{r}_{s}'].astype('i8')
    m=z!=y;mapping=a['orig'].astype('i8')
    assert m.sum()==round(len(y)*r/100)
    if variant.startswith('map'):
        p=np.random.default_rng(91000+int(variant[3:])).permutation(len(mapping))
        mapping=p[mapping[np.argsort(p)]]
        z[m]=mapping[y[m]]
    if variant=='two':
        mapping=a['two'].astype('i8')
        j=np.random.default_rng(s+81100).integers(0,2,size=m.sum())
        z[m]=mapping[y[m],j]
    assert np.array_equal(z!=y,m)
    return z,m,mapping
def semantic(a,z,validation=False):
    prefix='v' if validation and 'vnear' in a else ''
    ids=a['fit'] if validation else np.arange(len(z))
    nn=a[prefix+'near'];sim=a[prefix+'sim'].astype('f8');rows=np.arange(len(ids))
    assert len(nn)==len(ids)
    votes=np.zeros((len(ids),len(a['orig'])))
    np.add.at(votes,(rows[:,None],z[nn]),sim)
    votes/=sim.sum(1,keepdims=True)+1e-12
    return (votes.max(1)-votes[rows,z[ids]]).astype('f4')
def auc(score,m,h):
    sel=m|h
    return float(roc_auc_score(m[sel],score[sel]))
def make_weights(T,S,m,h,y,s):
    w={k:np.maximum(.05,1-x).astype('f4') for k,x in [('T',T),('S',S),('TSD',T*S)]}
    w.update(CE=np.ones(len(y),'f4'),T_floor01=np.maximum(.01,1-T),T_floor10=np.maximum(.1,1-T),
        T_permuted=np.random.default_rng(s+44901).permutation(w['T']))
    eta=w['T'][h].mean()/w['T'][~(m|h)].mean()
    rand=np.zeros(len(y),bool);rng=np.random.default_rng(s+19073)
    for cl in np.unique(y):
        count=int((h&(y==cl)).sum())
        if count:rand[rng.choice(np.flatnonzero(~m&(y==cl)),count,replace=False)]=True
    assert np.array_equal(np.bincount(y[h]),np.bincount(y[rand]))
    w['H_ratio']=np.where(h,eta,1.).astype('f4')
    w['class_matched']=np.where(rand,eta,1.).astype('f4')
    return w
def order_for(ids,sd,ep):
    return np.random.default_rng([sd,ep,140]).permutation(ids)
def coefficients(w,order,norm):
    x=w[order].astype('f8')
    # Normalize on the actual last batch too. Pair mode uses consecutive logical pairs.
    if norm=='window':
        den=np.add.reduceat(x,np.arange(0,len(x),16))
        out=x/np.repeat(den,16)[:len(x)]
    elif norm=='pair':
        den=np.add.reduceat(x,np.arange(0,len(x),2))
        q=np.minimum(8,np.ceil((len(x)-np.arange(0,len(x),16))/2))
        out=x/np.repeat(den,2)[:len(x)]/np.repeat(q,16)[:len(x)]
    else:raise ValueError(norm)
    assert np.allclose(np.add.reduceat(out,np.arange(0,len(out),16)),1)
    return out.astype('f4')
def effects(w,order,c,m,h):
    cc=np.empty(len(order),'f8');cc[order]=c
    vals={}
    for label,mask in zip('MHO',(m,h,~(m|h))):
        v=cc[mask]
        vals['weight_'+label]=float(w[mask].mean())
        vals['coef_'+label]=float(v.mean())
        vals['share_'+label]=float(v.sum()/cc.sum())
    vals['eta_H_O']=vals['weight_H']/vals['weight_O']
    return vals
