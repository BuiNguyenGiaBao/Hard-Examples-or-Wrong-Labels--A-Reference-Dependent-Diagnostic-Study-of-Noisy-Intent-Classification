"""Summaries computed from the current run. Keep the archived three-seed evidence separate."""
from shared import *
from sklearn.metrics import average_precision_score,precision_recall_curve
import pandas as pd,io
from scipy.stats import spearmanr
from functools import lru_cache
SCORES=['T','S','TSD']
KEY=['dataset','noise','rate_pct','seed']
def check(flag,msg):
    if not flag:raise ValueError(msg)
def zero_queue(s,m,h,kind):
    s=np.asarray(s);n=len(s)
    check(np.isfinite(s).all(),'nonfinite scores')
    if kind=='recall80':pop=m; k=.8*m.sum()
    else:pop=np.ones(n,bool);k=int(np.floor(n*int(kind)/100))
    vals=s[pop];threshold=np.partition(vals,-int(np.ceil(k)))[-int(np.ceil(k))]
    gt=s>threshold;tie=s==threshold
    a=(k-(gt & pop).sum())/(tie & pop).sum()
    check(0<=a<=1,'Invalid fractional tie')
    q=gt.astype(float)+a*tie
    tp=q[m].sum()
    return dict(operating=kind,queue_expected=q.sum(),queue_fraction=q.mean(),precision=tp/q.sum(),
        recall=q[m].mean(),flag_H=q[h].mean(),flag_O=q[~(m|h)].mean(),tp_expected=tp,
        alpha=a,threshold=threshold,n_tied=tie.sum(),expected_from_tie=a*tie.sum(),
        portion_from_tie=a*tie.sum()/q.sum(),expected_from_zero=q[s==0].sum(),
        fraction_zero=(s==0).mean(),fraction_zero_M=(s[m]==0).mean(),prevalence=m.mean())
@lru_cache(maxsize=2)
def masks(ds):
    with np.load(ROOT/(ds+'_ref.npz'),allow_pickle=False) as f:
        return {k:f[k].astype(bool) for k in ('primary','majority','tfidf','distil')}
def auc_boot(s,m,h,sd):
    # Stratified resampling. Count strict victories plus half of tied pairs.
    x=s[m];y=s[h];n=len(x);k=len(y)
    vals,idx=np.unique(np.r_[x,y],return_inverse=True)
    ix=idx[:n];iy=idx[n:];rng=np.random.default_rng(sd);res=[]
    for _ in range(1000):
        bx=ix[rng.integers(n,size=n)]
        by=iy[rng.integers(k,size=k)]
        counts=np.bincount(by,minlength=len(vals))
        res.append((counts.cumsum()-.5*counts)[bx].mean()/k)
    return np.quantile(res,[.025,.975]).tolist()
def enrich(x,path):
    if x['part']!='scores' or x['variant']!='orig' or 'diag' in x:return
    if not path.exists() or not (ROOT/(x['dataset']+'_ref.npz')).exists():return
    if hashfile(path)!=x['sha256']:raise ValueError('Score hash mismatch')
    with np.load(path,allow_pickle=False) as f:arr=dict(f)
    m=arr['M'];h=arr['H'];refs=masks(x['dataset'])
    if len(m)!=len(refs['primary']):raise ValueError('Reference order')
    assert np.array_equal(h,refs['primary']&~m)
    stats={}
    for method in SCORES:
        score=arr[method];assert abs(x[method]-auc(score,m,h))<1e-7
        p,r,t=precision_recall_curve(m,score)
        ix=np.unique(np.linspace(0,len(p)-1,min(301,len(p)),dtype=int))
        sets=[dict(reference=ref,n_H=int((v&~m).sum()),jaccard_before_mask=float((v&refs['primary']).sum()/(v|refs['primary']).sum()),mh=auc(score,m,v&~m)) for ref,v in refs.items()]
        qs=[zero_queue(score,m,h,o) for o in ['recall80','10','20']]
        lo,hi=auc_boot(score,m,h,170000+x['seed']+x['rate_pct']*100+10000*DS.index(x['dataset'])+1000*['asymmetric','instance','symmetric'].index(x['noise']))
        stats[method]=dict(refs=sets,work=qs,pr=[p[ix].round(6).tolist(),r[ix].round(6).tolist()],
            metrics=dict(mh=x[method],overall=auc(score,m,~m),mo=auc(score,m,~(m|h)),
                ap=average_precision_score(m,score),boot_lo=lo,boot_hi=hi))
    x['diag']=json.loads(json.dumps(stats,default=lambda v:v.item(),allow_nan=False))
    save(path.with_suffix('.json'),x)
def render(rows,csv,z,plots):
    a=[];b=[];s=[];pr=[]
    for x in rows.values():
        if 'diag' not in x:continue
        for method,g in x['diag'].items():
            key={k:x[k] for k in KEY};key['score']=method
            a.extend(dict(**key,**v) for v in g['refs'])
            b.extend(dict(**key,**v) for v in g['work'])
            s.append(dict(**key,**g['metrics']))
            if plots:pr.append((key,g['pr']))
    def out(name,data,fields):
        f=pd.DataFrame(data);csv(name+'_seed',f)
        gr=f.groupby(['dataset','noise','rate_pct','score']+fields)
        avg=gr.mean(numeric_only=True).drop(columns=['seed']);avg['n']=gr.size()
        csv(name+'_means',avg.reset_index())
    if not s:return
    out('M2_references',a,['reference']);out('M3_review',b,['operating'])
    csv('AUROC_bootstrap_by_seed',s)
    if not plots:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for ds in DS:
        if not any(k['dataset']==ds for k,_ in pr):continue
        fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
        for i,r in enumerate((20,40)):
            for j,kind in enumerate(('symmetric','asymmetric','instance')):
                ax=axes[i,j];seen=set()
                for key,(p,rec) in pr:
                    if (key['dataset'],key['noise'],key['rate_pct'])!=(ds,kind,r):continue
                    tag=key['score'];ax.step(rec,p,where='post',alpha=.58,color=['#106188','#bc5000','#6658a1'][SCORES.index(tag)],lw=1,label=tag if tag not in seen else None);seen.add(tag)
                ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',title=f'{kind} {r}%')
                ax.axhline(r/100,color='gray',ls=':',lw=.75)
                if seen:ax.legend(loc='lower left',fontsize=7)
                else:ax.set_visible(False)
        fig.suptitle(ds+' | M vs all unchanged | individual runs, sampled PR paths')
        stream=io.BytesIO();fig.savefig(stream,format='png',dpi=140);plt.close(fig)
        z.writestr('M3_PR_'+ds+'.png',stream.getvalue())
def scatter(avg,z):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for norm,f in avg.groupby('norm'):
        fig,axs=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
        for i,ds in enumerate(DS):
            for j,method in enumerate(SCORES):
                ax=axs[i,j];g=f[(f.dataset==ds)&(f.method==method)]
                for _,v in g.iterrows():
                    c={'symmetric':'#188578','asymmetric':'#9051a0','instance':'#bb5000'}[v.noise]
                    ax.scatter(v.auc,v.delta_pp,color=c,marker='o' if v.rate_pct==20 else '^')
                    ax.annotate(v.noise[:3]+str(v.rate_pct),(v.auc,v.delta_pp),xytext=(-12,6 if v.rate_pct==40 else -13),textcoords='offset points',color=c,fontsize=8)
                ax.axhline(0,color='gray',lw=.7);ax.margins(.23,.25)
                ax.set(title=ds+' / '+method,xlabel='M/H AUROC',ylabel='Macro-F1 vs CE (pp)')
        fig.suptitle(norm+' | condition means | sym = symmetric, asy = asymmetric, ins = instance-dependent')
        stream=io.BytesIO();fig.savefig(stream,format='png',dpi=140);plt.close(fig)
        z.writestr('M7_scatter_'+norm+'.png',stream.getvalue())
