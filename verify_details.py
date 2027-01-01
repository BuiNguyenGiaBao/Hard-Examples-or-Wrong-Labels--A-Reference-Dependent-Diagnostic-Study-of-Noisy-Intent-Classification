"""Verify individual M145 outputs supplied as folders, loose NPZs or nested Kaggle ZIPs."""
import argparse, csv, hashlib, io, json, sys, zipfile, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from experiment import (ROOT, DATA, RUNS, shared, diagnostics, classification, check_equal,
                        labels, require, verify_sources, dump)

def scan_zip(stream, names, level=0):
    with zipfile.ZipFile(stream) as z:
        for entry in z.infolist():
            base=Path(entry.filename.replace('\\','/')).name
            if base in names:
                require(entry.file_size<=8*1024**2,base+' is too large')
                yield base,z.read(entry)
            elif level<3 and base.lower().endswith('.zip') and entry.file_size<=128*1024**2:
                yield from scan_zip(io.BytesIO(z.read(entry)),names,level+1)

def files(paths,names):
    for root in paths:
        if not root.exists():raise FileNotFoundError(root)
        for f in root.rglob('*') if root.is_dir() else [root]:
            if not f.is_file():continue
            if f.name in names:yield f.name,f.read_bytes()
            elif f.suffix.lower()=='.zip':yield from scan_zip(f,names)

def check_detail(r,raw,y,a,bootstrap):
    name=r['key'];ds=r['dataset']
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:v=dict(data)
    if 'test_pred' in v:
        f,acc=classification(y['test'],v['test_pred'])
        check_equal([f,acc],[r.get('macro_f1',r.get('test_f1')),r['accuracy']],name)
    if r['part']=='M1':
        m=a[f"{r['noise']}_{r['rate_pct']}_{r['seed']}"]!=y['train']
        h=a['hard']&~m
        for row in r['effects']:
            ep=row['epoch'];order=v['rows_'+str(ep)].astype(int)
            check_equal(order,shared.order_for(np.arange(len(m)),r['seed'],ep),name)
            coeff=shared.coefficients(v['weight'],order,r['norm'])
            check_equal(coeff,v['coef_'+str(ep)],name)
            for k,u in shared.effects(v['weight'],order,coeff,m,h).items():
                check_equal(u,row[k],name,tol=1e-6)
        return
    curve=r['part']=='M5'
    job=(r.get('variant','curve'),ds,r['noise'],r['rate_pct'],r['seed'])
    observed,m,mp=shared.labels(job,y['train'],a)
    ix=a['fit'] if curve else np.arange(len(m))
    if 'mapping' in v:check_equal(mp,v['mapping'],name)
    for k,u in [('fit',ix),('z',observed[ix]),('M',m[ix]),('H',a['hard'][ix]&~m[ix]),('O',~(a['hard'][ix]|m[ix]))]:
        require(np.array_equal(v[k],u),name+' '+k)
    check_equal(v['S'],shared.semantic(a,observed,curve),name)
    hist=np.ascontiguousarray(v['history'].T)
    require(len(hist)==len(r['logs']),name)
    for i,row in enumerate(r['logs'],1):
        temporal=1-hist[:i].mean(axis=0)
        for k,score in [('T',temporal),('last',1-hist[i-1]),('TSD',temporal*v['S']),('S',v['S'])]:
            check_equal(shared.auc(score,v['M'],v['H']),row[k],name+' '+k)
        if curve:
            f,_=classification(y['val'],v['validation_pred'][i-1])
            check_equal(f,row['val_f1'],name)
    check_equal(v['T'],temporal,name)
    check_equal(v['TSD'],temporal*v['S'],name)
    if r.get('variant')=='orig':
        for method,info in r['diag'].items():
            for row in info['work']:
                q=diagnostics.zero_queue(v[method],v['M'],v['H'],row['operating'])
                for k,u in q.items():
                    if k!='operating':check_equal(u,row[k],name+' '+k)
            for row in info['refs']:
                h=diagnostics.masks(ds)[row['reference']]&~v['M']
                check_equal(shared.auc(v[method],v['M'],h),row['mh'],name)
            if bootstrap:
                rng_seed=170000+r['seed']+100*r['rate_pct']+10000*shared.DS.index(ds)+1000*['asymmetric','instance','symmetric'].index(r['noise'])
                ci=diagnostics.auc_boot(v[method],v['M'],v['H'],rng_seed)
                check_equal(ci,[info['metrics']['boot_lo'],info['metrics']['boot_hi']],name)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths',nargs='+',type=Path)
    ap.add_argument('--out',type=Path,default=ROOT/'output'/'details')
    ap.add_argument('--bootstrap',action='store_true',help='Also recompute 1000 resamples for every available original score set')
    ap.add_argument('--collect',action='store_true',help='Build a single verified ZIP only when all 470 unique NPZs match')
    ap.add_argument('--strict',action='store_true',help='Fail if coverage is incomplete')
    args=ap.parse_args()
    verify_sources()
    with zipfile.ZipFile(RUNS/'m145_logs.zip') as z:
        rows=list(csv.DictReader(io.StringIO(z.read('detail_index.csv').decode('utf-8-sig'))))
        records=json.loads(z.read('M145_state.json'))['records']
    fileset={x['file']:x for x in rows}
    a={d:shared.arrays(d) for d in shared.DS}
    y={d:{k:labels(d,k) for k in ('train','test','val')} for d in shared.DS}
    present=set();mismatch=set()
    collected={}
    for name,raw in files(args.paths,fileset):
        if hashlib.sha256(raw).hexdigest()!=fileset[name]['sha256']:
            mismatch.add(name);continue
        if name in present:continue
        r=records[name[:-4]]
        check_detail(r,raw,y[r['dataset']],a[r['dataset']],args.bootstrap)
        if args.collect:collected[name]=raw
        present.add(name)
        if len(present)%50==0:print('Verified',len(present),flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'coverage.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['file','zip','sha256','verified','other_hash_seen'])
        w.writeheader()
        for r in rows:w.writerow(dict(**r,verified=r['file'] in present,other_hash_seen=r['file'] in mismatch))
    status=dict(verified=len(present),expected=len(records),bootstrap=args.bootstrap,
                unavailable=sorted(set(fileset)-present),different_hash=sorted(mismatch))
    dump(args.out/'coverage.json',status)
    print(f"Verified {len(present)}/{len(records)}. Other hashes: {len(mismatch)}. Report: {args.out}")
    if args.collect:
        require(len(collected)==len(records),'Export skipped: provide the remaining NPZ files listed in coverage.csv')
        target=args.out/'M145_verified_details.zip'
        with zipfile.ZipFile(target.with_suffix('.partial'),'w',zipfile.ZIP_STORED) as z:
            for name,raw in sorted(collected.items()):z.writestr(name,raw)
            z.write(args.out/'coverage.csv','coverage.csv')
        target.with_suffix('.partial').replace(target)
        print(target)
    if not present or (args.strict and (len(present)!=len(records) or mismatch)):sys.exit(2)

if __name__=='__main__':main()
