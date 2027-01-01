"""Atomic ZIP summaries and bounded, independently extractable detail archives."""
from shared import *
import diagnostics
import zipfile,io
import pandas as pd
from scipy.stats import t,spearmanr
from collections import defaultdict
COND=['dataset','noise','rate_pct']; IDX=COND+['seed']
def mean_table(df,groups,cols):
    g=df.groupby(groups,sort=True)
    tab=g[cols].agg(['mean','std']);tab.columns=['_'.join(x) for x in tab.columns]
    tab['n']=g.size()
    return tab.reset_index()
def paired(f,groups,arm,metric,ref,scale=1.):
    out=[];per=[]
    for key,a in f.groupby(groups):
        tab=a.pivot(index='seed',columns=arm,values=metric)
        if ref not in tab:continue
        for alt in tab:
            if alt==ref:continue
            x=((tab[alt]-tab[ref])*scale).dropna()
            if not len(x):continue
            r=dict(**dict(zip(groups,key)),method_compared=alt,reference=ref)
            n=len(x);dev=x.std();ci=t.ppf(.975,n-1)*dev/np.sqrt(n) if n>1 else np.nan
            out.append(dict(**r,seeds=' '.join(map(str,x.index)),n=n,delta=x.mean(),sd=dev,lo=x.mean()-ci,hi=x.mean()+ci))
            per.extend(dict(**r,seed=k,delta=v) for k,v in x.items())
    return out,per
def lines(rows,ds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=rows[rows.dataset==ds]
    keys=selected[['noise','rate_pct']].drop_duplicates().values
    cols=min(2,len(keys));nr=math.ceil(len(keys)/cols)
    fig,ax=plt.subplots(nr,cols,figsize=(5.3*cols,3.2*nr+.45),squeeze=False,layout='constrained')
    for a in ax.flat:a.set_visible(False)
    for (kind,r),a in zip(keys,ax.flat):
        a.set_visible(True)
        sub=selected[(selected.noise==kind)&(selected.rate_pct==r)]
        for col,label,color in [('T','T cumulative','#104880'),('last','T last','#d16a2e'),('S','S','#078464'),('TSD','TSD','#844995')]:
            g=sub.groupby('epoch')[col];mu=g.mean();sd=g.std().fillna(0.)
            a.plot(mu.index,mu,label=label,color=color,marker='.',lw=1.4)
            a.fill_between(mu.index,mu-sd,mu+sd,color=color,alpha=.08)
        a.axhline(.5,linestyle='--',color='grey',lw=.9)
        a.set(title=f'{kind} {r}% | n={sub.seed.nunique()}',xlabel='Epoch',ylabel='M/H AUROC',xticks=list(range(1,11)),ylim=(0,1.02))
        a.legend(loc='lower left',ncol=2,fontsize=7,frameon=False)
    fig.suptitle(ds+'  /  fit only  /  seed mean and SD')
    b=io.BytesIO();fig.savefig(b,format='png',dpi=145);plt.close(fig)
    return b.getvalue()
def tables(records,z,plots):
    def csv(label,tab):
        frame=pd.DataFrame(tab)
        if len(frame):z.writestr(label+'.csv',frame.to_csv(index=False).encode('utf-8-sig'))
    def contrast(label,*args):
        ci,per=paired(*args)
        csv(label+'_CI95',ci);csv(label+'_paired',per)
        csv(label+'_CI95_5seeds',[r for r in ci if r['n']==5])
    def flat(r):return {k:v for k,v in r.items() if k not in ('key','signature','history_id','sha256','logs','effects','part','diag')}
    a=[];b=[];m=[];s=[];e=[];logs=[]
    for x in records.values():
        g=flat(x);key={n:g[n] for n in IDX}
        logs.extend(dict(**key,record=x['key'],**row) for row in x['logs'])
        if x['part']=='M1':
            a.append(g)
            b.extend(dict(**key,norm=x['norm'],method=x['method'],**row) for row in x['effects'])
        if x['part']=='scores':
            if g['variant']=='orig':s.append(g)
            if g['noise']=='asymmetric' and g['rate_pct']==40:m.append(g)
        if x['part']=='M5':
            e.extend(dict(**key,**row) for row in x['logs'])
    diagnostics.render(records,csv,z,plots)
    csv('epoch_logs',logs)
    if s:
        csv('M1_scores_per_seed',s)
        mh=pd.DataFrame(s).melt(id_vars=IDX,value_vars=['T','S','TSD'],var_name='method',value_name='auroc')
        contrast('MH_vs_T',mh,COND,'method','auroc','T')
        contrast('MH_S_vs_TSD',mh[mh.method!='T'],COND,'method','auroc','TSD')
        csv('M1_scores_means',mean_table(pd.DataFrame(s),COND,['T','S','TSD']))
    if a:
        f=pd.DataFrame(a);cf=pd.DataFrame(b)
        cols=COND+['norm','method']
        csv('M1_F1_seed',f);csv('M1_F1_means',mean_table(f,cols,['macro_f1','accuracy']))
        csv('M1_coefficients_epochs',cf)
        cs=cf.groupby(cols+['seed']).mean(numeric_only=True).drop(columns='epoch').reset_index()
        csv('M1_coefficients_seed',cs)
        csv('M1_coefficients_means',mean_table(cs,cols,[k for k in cs.columns if k not in cols+['seed']]))
        contrast('M1_vs_CE_pp',f,COND+['norm'],'method','macro_f1','CE',100.)
        if 'pair' in set(f.norm):contrast('M1_vs_pair_pp',f,COND+['method'],'norm','macro_f1','pair',100.)
        if s:
            scores=pd.DataFrame(s).melt(id_vars=IDX,value_vars=['T','S','TSD'],var_name='method',value_name='auc')
            tmp=f.merge(f[f.method=='CE'][IDX+['norm','macro_f1']].rename(columns={'macro_f1':'ce'}),on=IDX+['norm'])
            tmp=tmp.merge(scores,on=IDX+['method']).merge(cs,on=IDX+['norm','method'])
            tmp['delta_pp']=100*(tmp.macro_f1-tmp.ce)
            avg=tmp.groupby(cols)[['delta_pp','eta_H_O','auc']].mean().reset_index()
            avg['n']=tmp.groupby(cols).size().to_numpy()
            if plots and len(avg):diagnostics.scatter(avg,z)
            csv('M1_ranking_vs_learning',avg)
            corr=[]
            for (dataset,norm,method),gr in avg.groupby(['dataset','norm','method']):
                if len(gr)<3:continue
                for pred in ('auc','eta_H_O'):
                    corr.append(dict(dataset=dataset,norm=norm,method=method,predictor=pred,n=len(gr),
                       rho=spearmanr(gr[pred],gr.delta_pp).statistic if gr[pred].nunique()>1 and gr.delta_pp.nunique()>1 else None))
            csv('M1_spearman',corr)
    if m:
        f=pd.DataFrame(m);csv('M4_map_seed',f)
        csv('M4_map_means',mean_table(f,['dataset','variant'],['T','S','TSD','retained_noisy_labels']))
        for k in ['T','S','TSD']:contrast('M4_'+k+'_vs_orig',f,COND,'variant',k,'orig')
    if e:
        f=pd.DataFrame(e)
        csv('M5_epoch_seed',f)
        csv('M5_epoch_means',mean_table(f,COND+['epoch'],['T','S','TSD','last','val_f1']))
        csv('M5_prefix_1_3_5_10',f[f.epoch.isin([1,3,5,10])])
        csv('M5_selected',[flat(x) for x in records.values() if x['part']=='M5'])
        if plots:
            for ds in f.dataset.unique():z.writestr('M5_'+ds+'.png',lines(f,ds))
def restore(file,dest,sig):
    if file.is_dir():state=get(file/'M145_state.json');folder=file
    else:
        with zipfile.ZipFile(file) as z:state=json.loads(z.read('M145_state.json'))
        folder=file.parent
    if state['signature']!=sig:raise RuntimeError('Resume signature mismatch. Keep the same inputs, versions, precision and model. '+str(file))
    records=state['records']
    for key,rec in records.items():
        if not key.replace('_','').isalnum() or key!=rec['key'] or rec['signature']!=sig:raise ValueError('Invalid resume record')
        f=dest/(key+'.json')
        if f.exists() and get(f)['sha256']!=rec['sha256']:raise RuntimeError('Conflicting result '+key)
        if not f.exists():save(f,rec)
    # Details are optional for continuing training. Never load Python/torch checkpoints.
    def unpack(name,raw):
        k=Path(name).stem
        if k not in records:return
        dst=dest/(k+'.npz')
        if dst.exists():return
        if hashlib.sha256(raw).hexdigest()==records[k]['sha256']:dst.write_bytes(raw)
    for part in folder.glob('M145_part_*.zip'):
        try:
            with zipfile.ZipFile(part) as src:
                for x in src.infolist():
                    if x.filename.endswith('.npz') and x.file_size<=4*1024**2:unpack(x.filename,src.read(x))
        except zipfile.BadZipFile:print('Incomplete detail archive:',part,flush=True)
    for f in folder.glob('M145_part_*/*.npz'):
        if f.stat().st_size<=4*1024**2:unpack(f.name,f.read_bytes())
def archive(dest,out,opts,expected,stage,plots=False,parts=None):
    files=sorted(dest.glob('*.json'))
    rec={f.stem:get(f) for f in files}
    for key,x in rec.items():diagnostics.enrich(x,dest/(key+'.npz'))
    missing=sorted(set(expected)-set(rec))
    groups=defaultdict(list);omitted=[];index=[]
    for key,x in rec.items():
        path=dest/(key+'.npz')
        if not path.exists():omitted.append(key);continue
        groups[(x['dataset'],x['seed'])].append(path)
    # Independent ZIP files, never spanned volumes. Limit each to 8 MiB.
    created=set()
    for (ds,seed),paths in groups.items():
        packs=[[]];size=0
        for p in paths:
            b=p.stat().st_size+512
            if size+b>8*1024**2-256:packs.append([]);size=0
            packs[-1].append(p);size+=b
        for i,pack in enumerate(packs,1):
            name=f'M145_part_{ds}_{seed}_{i:02d}.zip'
            created.add(name)
            fp=out/name;tmp=fp.with_suffix('.partial')
            signature=[rec[p.stem]['sha256'] for p in pack]
            if parts is None or parts.get(name)!=signature or not fp.exists():
                with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
                    for p in pack:z.write(p,p.name)
                if tmp.stat().st_size>8*1024**2:raise ValueError('Detail archive exceeds threshold')
                tmp.replace(fp)
                if parts is not None:parts[name]=signature
            for p in pack:index.append(dict(file=p.name,zip=name,sha256=rec[p.stem]['sha256']))
    progress=dict(stage=stage,requested_records=len(expected),completed_records=len(expected)-len(missing),
          remaining_records=len(missing),total_records=len(rec),missing=missing,details_not_attached=omitted,
          diagnostic_missing=[k for k,x in rec.items() if k.endswith('_orig') and 'diag' not in x],parts=sorted(created),M1_arms=sum(x['part']=='M1' for x in rec.values()),
          M4_maps=sum(x['part']=='scores' and x['noise']=='asymmetric' and x['rate_pct']==40 for x in rec.values()),
          M5_curves=sum(x['part']=='M5' for x in rec.values()))
    target=out/'M145_summary.zip';tmp=target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr('M145_state.json',json.dumps(dict(signature=opts['signature'],records=rec),allow_nan=False))
        z.writestr('settings.json',json.dumps(opts,indent=2))
        z.writestr('progress.json',json.dumps(progress,indent=2))
        z.writestr('detail_index.csv',pd.DataFrame(index).to_csv(index=False))
        tables(rec,z,plots)
        for p in ['shared.py','reports.py','diagnostics.py','train.py','manager.py','checks.json','CLINC_LICENSE.txt','POLYAI_LICENSE.txt']:
            if (ROOT/p).exists():z.write(ROOT/p,'protocol/'+p)
    tmp.replace(target)
    return progress
