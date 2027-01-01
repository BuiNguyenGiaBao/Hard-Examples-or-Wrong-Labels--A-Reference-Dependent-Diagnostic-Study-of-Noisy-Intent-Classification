from shared import *
from reports import archive,restore
import sys,subprocess,importlib.metadata as meta,platform,traceback
def execute(cfg):
    out=Path(cfg['out']);out.mkdir(exist_ok=True,parents=True)
    jobs=list(tasks(cfg));expect=sorted(set(x for j in jobs for x in keys(j,cfg)))
    start=time.time()
    opts=dict(model_id=cfg['id'],precision='fp16_amp' if cfg['fp16'] else 'fp32',batch_size=16,eval_batch=64,
           max_length=128,optimizer='AdamW',lr=2e-5,eps=1e-8,weight_decay=.01,warmup_ratio=.06,clip=1.,
           devices=cfg['devices'],cpu_test=cfg.get('test_cpu',False),data=cfg['data_hash'],
           source={f:hashfile(ROOT/f) for f in ['shared.py','train.py']},
           packages={p:meta.version(p) for p in ['torch','transformers','numpy','scikit-learn','tokenizers']})
    sig=hashlib.sha256(json.dumps(opts,sort_keys=True).encode()).hexdigest()
    opts.update(signature=sig,stage=cfg['stage'],seeds=cfg['seeds'],pair=cfg['pair'],maps=cfg['maps'],wide=cfg['wide'],
                hours=cfg['hours'],python=platform.python_version(),
                note='M1 shares 3 epochs. M4 is evaluated after 3 CE epochs. M5 uses CE and a separate ten-epoch validation protocol.')
    dest=ROOT/('cache_'+sig[:16]);dest.mkdir(exist_ok=True)
    target=out/'M145_summary.zip'
    inputs=list(map(Path,cfg['resume']))
    if target.is_file():inputs.append(target)
    for old in inputs:
        print('Resume from',old,flush=True)
        restore(old,dest,sig)
    cfg.update(signature=sig,state=str(dest),deadline=start+cfg['hours']*3600)
    save(ROOT/'live.json',cfg)
    for f in dest.glob('*.json'):
        rec=get(f);assert rec['signature']==sig
        p=f.with_suffix('.npz')
        if p.exists() and hashfile(p)!=rec['sha256']:raise RuntimeError('Damaged detail '+str(p))
    parts={};last=None
    def refresh(force=False):
        nonlocal last
        n=sum(1 for f in dest.glob('*.json'))
        if force or n!=last:
            status=archive(dest,out,opts,expect,cfg['stage'],plots=force,parts=parts)
            last=n
            print(f"ZIP updated: {status['completed_records']}/{len(expect)} records | {len(status['details_not_attached'])} previous details not attached.",flush=True)
            return status
    def done(job):
        return all((dest/(k+'.json')).is_file() for k in keys(job,cfg))
    pending=[j for j in jobs if not done(j)]
    print('Unfinished cases',len(pending),'of',len(jobs),'| estimated remaining updates before partial-arm skips:',sum(cost(j,cfg) for j in pending),flush=True)
    refresh()
    if not pending:
        refresh(True);print('Already complete.');return
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
       CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_TF='0',USE_FLAX='0',TRANSFORMERS_VERBOSITY='error',HF_HUB_OFFLINE='1')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible)<2:visible=['0','1']
    processes=[];running={};elapsed=0.;effort=0.;last_update=0;ended=False
    try:
        for i in range(2):
            processes.append(subprocess.Popen([sys.executable,'-u',str(ROOT/'train.py'),str(ROOT/'live.json')],
                env=dict(env,CUDA_VISIBLE_DEVICES=visible[i].strip()),stdin=subprocess.PIPE,text=True))
        while pending or running:
            now=time.time()
            if now-last_update>=4:refresh();last_update=now
            for i,proc in enumerate(processes):
                marker=ROOT/f'finished_{i}.flag'
                if i in running and marker.exists():
                    job,when=running.pop(i)
                    if not done(job):raise ValueError('Missing output for '+str(job))
                    elapsed+=time.time()-when;effort+=cost(job,cfg)
                    nextwork=sum(cost(j,cfg) for j in pending)
                    print('Finished',job,'| queue estimate (h), excluding active jobs:',round(nextwork*elapsed/(2*effort*3600),2),flush=True)
                if proc.poll() is not None:
                    if proc.returncode or time.time()<cfg['deadline']-1:raise RuntimeError('Worker stopped unexpectedly, inspect traceback.')
                    continue
                if i not in running and pending and time.time()<cfg['deadline']-min(60,0.1*3600*cfg['hours']):
                    marker.unlink(missing_ok=True)
                    job=pending.pop(0)
                    running[i]=(job,time.time())
                    print('Start GPU',i,job,flush=True)
                    proc.stdin.write(json.dumps(dict(job=job,done=str(marker)))+'\n');proc.stdin.flush()
            if time.time()>=cfg['deadline'] or (pending and not running):break
            time.sleep(.5)
        ended=True
    finally:
        for proc in processes:
            if not ended and proc.poll() is None:proc.terminate()
            try:proc.stdin.close()
            except BrokenPipeError:pass
        for proc in processes:
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait()
        final=refresh(True)
    if any(proc.returncode for proc in processes):raise RuntimeError('Worker failure. Check log. Finished records preserved.')
    print('Completed.' if not final['remaining_records'] else 'Time budget reached. Keep the ZIP files and resume next session.')
if __name__=='__main__':execute(get(ROOT/'options.json'))
