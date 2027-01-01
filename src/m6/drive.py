from pathlib import Path
import os,sys,subprocess,time,json,hashlib,zipfile,math,platform,importlib.metadata as meta
import pandas as pd
import numpy as np
from scipy.stats import t
root=Path(__file__).resolve().parent
cfg=json.loads((root/'options.json').read_text())
out=Path(cfg['out'])
out.mkdir(parents=True,exist_ok=True)
test=cfg.get('test_cpu',False)
ds=['banking77','clinc150']
conds=[('asymmetric',40),('instance',40),('symmetric',40),('asymmetric',20),('instance',20),('symmetric',20)]
stages={'pilot':(1,[42]),'headline':(2,[42,52,62]),'all':(6,[42,52,62]),'five':(6,[42,52,62,72,82])}
def plan(stage):
    n,seeds=stages[stage]
    return [(d,k,r,s,arm) for group in [seeds] for k,r in conds[:n] for s in group
            for arm in ('CE','ELR','GCE','early') for d in ds]
def name(job):return '_'.join(map(str,job))+'.json'
def dump(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def total(job):
    d,_,_,_,a=job
    return math.ceil((14998 if d==ds[1] else (9002 if a=='early' else 10003))/16)*(10 if a=='early' else 5)
def main():
    start=time.time()
    jobs=plan(cfg['stage']);allowed={name(j):j for j in plan('five')}
    workers=2
    opts=dict(precision='fp16_amp' if cfg['fp16'] else 'fp32',batch_size=16,eval_batch=64,clip=1.,lr=2e-5,
        warmup_ratio=.06,weight_decay=.01,elr_beta=.7,elr_lambda=3.,patience=2,gce_q=.7,semantic_floor=.05,semantic_start=4,model_id=cfg['id'],test_cpu=test,
        source={p.name:digest(p) for p in [root/'worker.py',*root.glob('*.npz'),*(root/(key+'.json') for key in ds)]},
        version={k:meta.version(k) for k in ['torch','transformers','tokenizers','numpy','scikit-learn','pandas','scipy']})
    sig=hashlib.sha256(json.dumps(opts,sort_keys=True).encode()).hexdigest()
    cfg.update(signature=sig,deadline=start+3600*cfg['hours'])
    dump(root/'live.json',cfg)
    state=root/('jobs_'+sig[:12]);state.mkdir(exist_ok=True)
    target=out/'M6_5seed.zip'
    for f in [target,*map(Path,cfg['resume'])]:
        if not f.is_file():continue
        with zipfile.ZipFile(f) as z:
            if json.loads(z.read('settings.json'))['signature']!=sig:
                raise RuntimeError(f'Cannot merge different code, model, precision or library versions: {f}. Use a clean output folder for a new protocol.')
            for item in z.namelist():
                if not item.startswith('jobs/'):continue
                key=item[5:]
                if key not in allowed:raise ValueError(key)
                row=json.loads(z.read(item))
                assert row['signature']==sig and row['job']==list(allowed[key])
                if not (state/key).exists():dump(state/key,row)
    for p in state.glob('*.json'):
        assert p.name in allowed and json.loads(p.read_text())['signature']==sig
    todo=[j for j in jobs if not (state/name(j)).exists()]
    orig=len(todo)
    def report():
        files=sorted(state.glob('*.json'))
        rows=[];logs=[]
        for f in files:
            a=json.loads(f.read_text())
            d,k,r,s,arm=a['job']
            base=dict(dataset=d,noise=k,rate_pct=r,seed=s)
            for met,values in a['metrics'].items():
                rows.append(dict(**base,method=met,epoch=values['epoch'],train_n=a['train_n'],changed=a['changed'],
                       macro_f1=values['macro_f1'],accuracy=values['accuracy']))
            logs.extend(dict(**base,arm=arm,**row) for row in a['history'])
        completed=sum((state/name(j)).exists() for j in jobs)
        progress=dict(stage=cfg['stage'],requested=len(jobs),completed=completed,remaining=len(jobs)-completed,
            total_saved=len(files),missing=[name(j) for j in jobs if not (state/name(j)).exists()])
        tmp=target.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            z.writestr('settings.json',json.dumps(dict(**opts,signature=sig),indent=2))
            z.writestr('progress.json',json.dumps(progress,indent=2))
            for f in files:z.write(f,'jobs/'+f.name)
            for nm in ['worker.py','drive.py','checks.json','CLINC_LICENSE.txt','POLYAI_LICENSE.txt']:
                if (root/nm).exists():z.write(root/nm,'protocol/'+nm)
            for d in ds:
                import io
                with np.load(root/(d+'.npz'),allow_pickle=False) as arrays:
                    b=io.BytesIO()
                    np.savez(b,**{k:arrays[k] for k in arrays.files if k in ('fit','vi','hard') or k.startswith(('symmetric_','instance_','asymmetric_'))})
                    z.writestr('indices/'+d+'.npz',b.getvalue())
            def csv(key,frame):z.writestr(key,pd.DataFrame(frame).to_csv(index=False).encode('utf-8-sig'))
            if rows:
                a=pd.DataFrame(rows);csv('seed_results.csv',a);csv('epochs.csv',logs)
                cond=['dataset','noise','rate_pct']
                means=a.groupby(cond+['method']).macro_f1.agg(['mean','std','count']).reset_index()
                csv('macro_f1.csv',means)
                pairs=[];cis=[]
                for keys,g in a.groupby(cond):
                    table=g.pivot(index='seed',columns='method',values='macro_f1')
                    for met,ref in [('ELR','CE'),('GCE','CE'),('S','CE'),('S','ELR'),('S','GCE'),('CE_early','CE_val5'),('CE_matched','CE_val5'),('S_early','S_val5'),('S_val5','CE_val5'),('S_early','CE_early'),('S_early','CE_matched')]:
                        if met not in table or ref not in table:continue
                        v=(100*(table[met]-table[ref])).dropna()
                        if not len(v):continue
                        rec=dict(**dict(zip(cond,keys)),method=met,reference=ref)
                        pairs.extend(dict(**rec,seed=i,delta_pp=x) for i,x in v.items())
                        half=t.ppf(.975,len(v)-1)*v.std()/math.sqrt(len(v)) if len(v)>1 else np.nan
                        cis.append(dict(**rec,n=len(v),seeds=' '.join(map(str,v.index)),mean_pp=v.mean(),sd_pp=v.std(),
                                        ci_low_pp=v.mean()-half,ci_high_pp=v.mean()+half))
                if pairs:
                    csv('paired_seed.csv',pairs);csv('paired_CI95.csv',cis)
                    full=[v for v in cis if v['n']==5]
                    if full:csv('paired_CI95_5seeds.csv',full)
        tmp.replace(target)
        print(f"Saved {completed}/{len(jobs)} runs for {cfg['stage']}. File {target}",flush=True)
    report()
    if not todo:return
    procs=[];current={};accum=0
    indices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(indices)<workers:indices=['0','1']
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
       TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_TF='0',USE_FLAX='0',
       TRANSFORMERS_VERBOSITY='error',HF_HUB_OFFLINE='1')
    try:
        for i in range(workers):
            procs.append(subprocess.Popen([sys.executable,'-u',str(root/'worker.py'),str(root/'live.json')],
                env=dict(env,CUDA_VISIBLE_DEVICES=indices[i]),stdin=subprocess.PIPE,text=True))
        while todo or current:
            changed=False
            for i,p in enumerate(procs):
                if i in current:
                    job=current[i];f=state/name(job)
                    if f.exists():
                        a=json.loads(f.read_text());accum+=a['seconds']
                        del current[i];changed=True
                        print('Finished',i,job,'seconds',round(a['seconds'],2),flush=True)
                if p.poll() is not None:
                    if p.returncode or time.time()<cfg['deadline']-1:raise RuntimeError('Worker stopped unexpectedly. See traceback above.')
                    continue
                if i not in current and todo and time.time()<cfg['deadline']-min(60,cfg['hours']*360):
                    job=todo.pop(0);current[i]=job
                    p.stdin.write(json.dumps(dict(job=job,file=str(state/name(job))))+'\n');p.stdin.flush()
                    print('Start GPU',i,job,flush=True)
            if changed:
                report()
                n=orig-len(todo)-len(current)
                if n>=6:print('Approx. remaining hours at current mean job time:',round(accum/n*(len(todo)+len(current))/7200,2),flush=True)
            if time.time()>=cfg['deadline'] or (not current and todo):break
            time.sleep(.08 if test else .6)
    finally:
        for p in procs:
            try:p.stdin.close()
            except BrokenPipeError:pass
        for p in procs:
            try:p.wait(timeout=60)
            except subprocess.TimeoutExpired:p.terminate();p.wait()
        report()
    if any(p.returncode for p in procs):raise RuntimeError('Incomplete worker. Restore from the last ZIP.')
    print('Finished' if all((state/name(j)).exists() for j in jobs) else 'Time limit reached. Resume from ZIP.',flush=True)
if __name__=='__main__':main()
