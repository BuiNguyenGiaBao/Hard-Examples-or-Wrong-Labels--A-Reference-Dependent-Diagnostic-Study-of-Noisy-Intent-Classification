from pathlib import Path
import zipfile,json,sys,os,hashlib,csv,io,platform,importlib.metadata as md
import numpy as np
import noise
from scipy.stats import hypergeom
ROOT=Path(__file__).resolve().parent
def replay():
    rows=[];cls=[];states={}
    for ds in ['banking77','clinc150']:
        text=json.loads((ROOT/(ds+'.json')).read_text())['train']
        y=np.asarray(text['label'])
        with np.load(ROOT/(ds+'.npz')) as f:a=dict(f)
        with np.load(ROOT/(ds+'_ref.npz')) as f:ref=dict(f)
        n=len(y);mapping=dict(enumerate(map(int,a['orig'])));nc=len(mapping)
        assert all(k!=v for k,v in mapping.items()) and np.array_equal(ref['primary'],a['hard'])
        assert np.array_equal(ref['refits'].sum(0)>=2,ref['majority'])
        assert np.array_equal(np.sort(np.flatnonzero(ref['tfidf'])),np.sort(np.argsort(ref['margin'],kind='stable')[:a['hard'].sum()]))
        for sd in (42,52,62,72,82):
            states[str(sd)]=np.random.default_rng(sd).bit_generator.state
            for r in (20,40):
                for k in ('symmetric','asymmetric','instance'):
                    if k=='symmetric':z,m=noise.inject_symmetric_noise(y,nc,r/100,sd)
                    if k=='asymmetric':z,m=noise.inject_semantic_asymmetric_noise(y,mapping,r/100,sd)
                    if k=='instance':z,m=noise.inject_instance_dependent_noise(y,ref['difficulty'],mapping,r/100,sd)
                    key=f'{k}_{r}_{sd}'
                    if not(np.array_equal(z,a[key]) and np.array_equal(m,z!=y) and m.sum()==round(n*r/100)):
                        raise RuntimeError('Noise replay mismatch '+ds+' '+key+' NumPy '+np.__version__)
                    base=dict(dataset=ds,noise=k,rate_pct=r,seed=sd)
                    H=ref['primary'];over=int((H&m).sum())
                    rows.append(dict(**base,N=n,M=int(m.sum()),H_ref=int(H.sum()),M_intersection_H_ref=over,H=int((H&~m).sum()),
                         expected_H_if_uniform=H.sum()*(1-m.mean()) if k!='instance' else '',
                         upper_tail=hypergeom.sf(over-1,n,int(H.sum()),int(m.sum())) if k!='instance' else '',
                         mask_sha=hashlib.sha256(m.tobytes()).hexdigest(),regenerated=True,archived_seed=sd in (42,52,62)))
                    cnt=np.bincount(y[m],minlength=nc)
                    cls.extend(dict(**base,source=i,changed=int(v)) for i,v in enumerate(cnt))
    return rows,cls,states
def tocsv(rows):
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')
def prepare(out,tag):
    import torch
    rows,cls,states=replay()
    versions=dict(python=platform.python_version(),packages={k:md.version(k) for k in ('torch','numpy','scipy','pandas','scikit-learn','transformers','safetensors','tokenizers','huggingface-hub','matplotlib')},
                  cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    target=out/('M9_'+tag+'_inputs.zip')
    temp=target.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('mask_replay.csv',tocsv(rows));z.writestr('changed_by_class.csv',tocsv(cls))
        z.writestr('rng_initial.json',json.dumps(states,indent=2));z.writestr('environment.json',json.dumps(versions,indent=2))
        for p in sorted(ROOT.iterdir()):
            if p.suffix in ('.npz','.py','.csv','.txt','.json') and p.name not in ['options.json','live.json','survey.py'] and p.is_file() and not p.name.startswith('finished_'):
                z.write(p,p.name)
        z.writestr('README.txt','Run the paired Kaggle notebook to train. For offline checks, extract this ZIP and run python audit.py. Row IDs start at zero. The archive_ files document older runs only. No training conclusions should be drawn from the archived values for the five-seed rerun. Report selected validation epochs separately from fixed-budget results. Review data must be kept private until consent and licensing are checked.')
    temp.replace(target)
    if tag=='M145':
        with zipfile.ZipFile(out/'M2_review.zip','w',zipfile.ZIP_DEFLATED) as z:
            for ds in ('banking77','clinc150'):
                for name in ['rater_A','rater_B','adjudicated','key','intents']:
                    z.write(ROOT/(ds+'_'+name+'.csv'),ds+'/'+name+'.csv')
                z.write(ROOT/(ds+'_rater_A.csv'),ds+'/original.csv')
            z.write(ROOT/'survey.py','summarize.py')
            z.writestr('README.txt',('Mỗi bộ có 200 câu lấy từ H gốc còn giữ nhãn ở bất đối xứng 40%, seed 42. Seed rút mẫu 1947. Mỗi người đánh giá nhận một phiếu riêng cùng intents.csv. Giữ riêng key.csv. Không sửa thứ tự dòng, mã, văn bản hoặc nhãn gốc. Điền decision bằng correct, ambiguous, wrong hoặc uncertain. Chạy python summarize.py sau khi giải nén để lấy danh sách bất đồng và kappa. Sau khi thảo luận, hoàn tất adjudicated.csv rồi chạy lại để có tỷ lệ. Không suy rộng sang mọi nhóm H.').encode('utf8'))
    print('M9 OK | 60/60 masks and observed labels |',target,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:print('Replayed',len(replay()[0]),'cases')
    else:prepare(Path(sys.argv[1]),sys.argv[2])
