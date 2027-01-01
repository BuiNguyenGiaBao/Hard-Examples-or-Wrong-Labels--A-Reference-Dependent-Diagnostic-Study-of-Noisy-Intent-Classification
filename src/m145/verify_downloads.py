"""Verify multiple downloaded sessions without overwriting the ZIPs. Python standard library only."""
from pathlib import Path
import sys, zipfile, json, hashlib
root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
zips=list(root.rglob('M145_summary*.zip'))
if not zips:raise SystemExit('Missing M145_summary.zip. Put each session in a separate subfolder.')
records={};sig=None
for f in zips:
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None, f
        state=json.loads(z.read('M145_state.json'))
        if sig is None:sig=state['signature']
        if sig!=state['signature']:raise SystemExit('Incompatible protocols in '+str(f))
        for k,v in state['records'].items():
            if not k.replace('_','').isalnum():raise ValueError('Unsafe record ID')
            name=k+'.npz'
            if name in records and records[name]!=v['sha256']:raise ValueError('Conflicting record '+k)
            records[name]=v['sha256']
    print(f.name,len(state['records']),'records')
dest=root/'verified_npz'
dest.mkdir(exist_ok=True)
seen=set()
for f in sorted(root.rglob('M145_part_*.zip')):
    with zipfile.ZipFile(f) as z:
        for info in z.infolist():
            if info.filename not in records or info.file_size>8*1024**2:continue
            b=z.read(info)
            if hashlib.sha256(b).hexdigest()!=records[info.filename]:
                raise SystemExit('Checksum mismatch for '+info.filename+' in '+str(f))
            if info.filename not in seen:
                (dest/info.filename).write_bytes(b);seen.add(info.filename)
missing=sorted(set(records)-seen)
(root/'missing_downloads.txt').write_text('\n'.join(missing),encoding='utf8')
print(f'Verified {len(seen)}/{len(records)} detail files. Output: {dest}')
if missing:raise SystemExit('Check missing_downloads.txt. Only the detailed arrays are missing, not the summary metrics.')

