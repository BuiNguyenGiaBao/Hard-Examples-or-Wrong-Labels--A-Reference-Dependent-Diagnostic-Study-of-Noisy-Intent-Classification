"""Offline regeneration. Run python reproduce.py after installing requirements.txt."""
from pathlib import Path
import sys, os, io, json, zipfile, argparse, itertools, platform
os.environ.setdefault('MPLBACKEND','Agg')
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t
from experiment import (ROOT, DATA, RUNS, SEEDS, CFG, CONTRASTS, audit, shared,
                        verify_sources, labels, classification, check_equal, require, dump, read)
import reports

def compare(actual, file, name):
    left = pd.read_csv(actual)
    right = pd.read_csv(file)
    pd.testing.assert_frame_equal(left,right,check_dtype=False,check_exact=False,
                                  rtol=1e-9,atol=1e-10,obj=name)

def check_tables(path, tag):
    with zipfile.ZipFile(ROOT/'reference'/(tag+'_tables.zip')) as ref:
        for name in ref.namelist():
            compare(path/name,io.BytesIO(ref.read(name)),name)
        return len(ref.namelist())

def masks(folder):
    rows, counts, states = audit.replay()
    require(len(rows)==60,'Unexpected replay size')
    for fname,values in [('mask_replay.csv',rows),('changed_by_class.csv',counts)]:
        (folder/fname).write_bytes(audit.tocsv(values))
        compare(folder/fname,ROOT/'reference'/fname,fname)
    dump(folder/'rng_initial.json',states)
    require(states==read(ROOT/'reference/rng_initial.json'),'RNG state mismatch')
    for ds in shared.DS:
        a=shared.arrays(ds)
        y=labels(ds,'train')
        export=dict(clean=y,fit=a['fit'],vi=a['vi'],primary=a['hard'])
        for k,r in shared.CONDS:
            for seed in SEEDS:
                name=f'{k}_{r}_{seed}'
                export['mask_'+name]=a[name]!=y
                export['observed_'+name]=a[name]
        for seed in SEEDS:
            for variant in ['orig','two']+['map'+str(i) for i in range(1,6)]:
                noisy,mask,mp=shared.labels((variant,ds,'asymmetric',40,seed),y,a)
                export['targets_'+variant]=mp
                export[f'asym40_{variant}_{seed}']=noisy
        np.savez_compressed(folder/(ds+'_masks_maps.npz'),**export)
    return len(rows)

def ranking(path, plots):
    with zipfile.ZipFile(RUNS/'m145_logs.zip') as z:
        state=json.loads(z.read('M145_state.json'))
        index=pd.read_csv(z.open('detail_index.csv')).set_index('file').sha256.to_dict()
    records=state['records']
    require(state['signature']==read(RUNS/'m145_settings.json')['signature'],'M145 signature')
    expected={k for j in shared.tasks(CFG) for k in shared.keys(j,CFG)}
    require(set(records)==expected and len(expected)==470,'M145 coverage')
    require(set(index)=={k+'.npz' for k in expected},'Detail index')
    truth={d:labels(d,'train') for d in shared.DS}
    arrays={d:shared.arrays(d) for d in shared.DS}
    for name,x in records.items():
        require(x['signature']==state['signature'] and name==x['key'] and x['sha256']==index[name+'.npz'],name)
        ds=x['dataset']
        if x['part']=='M1':
            warmup=name.split('_window_')[0]+'_orig'
            require(x['history_id']==records[warmup]['history_id'],name+' warmup')
            continue
        curve=x['part']=='M5'
        if curve:
            require(len(x['logs'])==10,name)
            best=max(x['logs'],key=lambda e:e['val_f1'])
            require(best['epoch']==x['selected'] and best['val_f1']==x['val_f1'],name+' selection')
        variant='curve' if curve else x['variant']
        job=(variant,ds,x['noise'],x['rate_pct'],x['seed'])
        a=arrays[ds]
        z,m,mapping=shared.labels(job,truth[ds],a)
        if not curve:
            require(m.sum()==x['M'] and (a['hard'] & ~m).sum()==x['H'], name+' groups')
        if variant=='orig':
            require(set(x['diag'])=={'T','S','TSD'},name+' diagnostics')
        ix=a['fit'] if curve else slice(None)
        h=a['hard'][ix]&~m[ix]
        score=shared.semantic(a,z,curve)
        value=shared.auc(score,m[ix],h)
        for row in x['logs']:check_equal(value,row['S'],name+' semantic AUROC')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as dest:
        reports.tables(records,dest,plots)
    with zipfile.ZipFile(buf) as z:
        for name in z.namelist():
            require(Path(name).name==name,name)
            (path/name).write_bytes(z.read(name))
    return len(records),check_tables(path,'m145')

def baseline(path):
    expected=set(itertools.product(shared.DS,shared.CONDS,SEEDS,['CE','ELR','GCE','early']))
    signature=read(RUNS/'m6_settings.json')['signature']
    test={ds:labels(ds) for ds in shared.DS}
    rows=[]; logs=[]
    with zipfile.ZipFile(RUNS/'m6_jobs.zip') as z:
        for filename in sorted(z.namelist()):
            x=json.loads(z.read(filename))
            ds,k,r,seed,arm=x['job']
            expected.remove((ds,(k,r),seed,arm))
            require(x['signature']==signature,filename)
            base=dict(dataset=ds,noise=k,rate_pct=r,seed=seed)
            logs.extend(dict(**base,arm=arm,**e) for e in x['history'])
            for method,v in x['metrics'].items():
                f1,acc=classification(test[ds],v['pred'])
                check_equal([f1,acc],[v['macro_f1'],v['accuracy']],filename)
                rows.append(dict(**base,method=method,epoch=v['epoch'],train_n=x['train_n'],
                                 changed=x['changed'],macro_f1=f1,accuracy=acc))
    require(not expected and len(rows)==540,'M6 incomplete')
    def csv(name,frame):
        pd.DataFrame(frame).to_csv(path/(name+'.csv'),index=False,encoding='utf-8-sig')
    f=pd.DataFrame(rows)
    csv('seed_results',f); csv('epochs',logs)
    cols=['dataset','noise','rate_pct']
    csv('macro_f1',f.groupby(cols+['method']).macro_f1.agg(['mean','std','count']).reset_index())
    pairs=[];cis=[]
    for key,g in f.groupby(cols):
        table=g.pivot(index='seed',columns='method',values='macro_f1')
        require(tuple(table.index)==SEEDS and not table.isnull().values.any(),str(key))
        for method,ref in CONTRASTS:
            v=100*(table[method]-table[ref])
            rec=dict(**dict(zip(cols,key)),method=method,reference=ref)
            pairs.extend(dict(**rec,seed=i,delta_pp=x) for i,x in v.items())
            half=t.ppf(.975,len(v)-1)*v.std()/np.sqrt(len(v))
            cis.append(dict(**rec,n=len(v),seeds=' '.join(map(str,v.index)),mean_pp=v.mean(),
                            sd_pp=v.std(),ci_low_pp=v.mean()-half,ci_high_pp=v.mean()+half))
    require(len(cis)==132,'M6 contrasts')
    csv('paired_seed',pairs);csv('paired_CI95',cis);csv('paired_CI95_5seeds',cis)
    return len(rows),check_tables(path,'m6')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'output')
    ap.add_argument('--no-plots',action='store_true')
    args=ap.parse_args()
    verify_sources()
    out=args.out.resolve()
    for d in ('audit','m145','m6'):(out/d).mkdir(parents=True,exist_ok=True)
    status=out/'verification.json'
    dump(status,{'status':'incomplete'})
    checks={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__}
    print('Checking the corruption generator and per-class counts...',flush=True)
    checks['mask_cases']=masks(out/'audit')
    print('Rebuilding M145 from seed records and validating semantic scores...',flush=True)
    checks['m145_records'],checks['m145_tables']=ranking(out/'m145',not args.no_plots)
    print('Recomputing M6 F1, accuracy and paired intervals from predictions...',flush=True)
    checks['m6_predictions_sets'],checks['m6_tables']=baseline(out/'m6')
    checks['m6_jobs']=240
    checks['plots_requested']=not args.no_plots
    checks['status']='PASS'
    checks['scope']='Mask replay, semantic AUROC, M145 log aggregation, M6 predictions, archived CSV comparison. See verify_details.py for NPZ checks.'
    dump(status,checks)
    print(json.dumps(checks,indent=2))
    print('Results:',out)

if __name__=='__main__':main()
