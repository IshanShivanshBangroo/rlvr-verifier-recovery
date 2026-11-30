"""Restore byte-identical saved study evidence locally; makes no model calls."""
from pathlib import Path
import gzip, hashlib, io, json, tarfile

BASE=Path(__file__).resolve().parent
manifest=json.loads((BASE/'RAW_EVIDENCE_MANIFEST.json').read_text())
with tarfile.open(fileobj=io.BytesIO(gzip.decompress((BASE/'raw_evidence.tar.gz').read_bytes())),mode='r:') as tf:
    assert set(tf.getnames())==set(manifest), 'Unexpected archive inventory'
    for item in tf.getmembers():
        assert item.isfile() and not Path(item.name).is_absolute() and '..' not in Path(item.name).parts
        data=tf.extractfile(item).read(); expected=manifest[item.name]
        assert len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256']
        path=BASE/item.name; path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert path.read_bytes()==data, f'Existing evidence differs: {item.name}'
        else:path.write_bytes(data)
for rel in ('combined_v2.jsonl','analysis_v2/analysis.json','analysis_v2/independently_scored.jsonl'):
    data=gzip.decompress((BASE/(rel+'.gz')).read_bytes()); path=BASE/rel
    if path.exists():assert path.read_bytes()==data, f'Existing evidence differs: {rel}'
    else:path.write_bytes(data)
assert hashlib.sha256((BASE/'combined_v2.jsonl').read_bytes()).hexdigest()=='8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe'
SENS=BASE/'reasoning_sensitivity'
sm=json.loads((SENS/'RAW_EVIDENCE_MANIFEST.json').read_text())
with tarfile.open(fileobj=io.BytesIO(gzip.decompress((SENS/'raw_evidence.tar.gz').read_bytes())),mode='r:') as tf:
    assert set(tf.getnames())==set(sm)
    for item in tf.getmembers():
        assert item.isfile() and not Path(item.name).is_absolute() and '..' not in Path(item.name).parts
        data=tf.extractfile(item).read();expected=sm[item.name]
        assert len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256']
        path=SENS/item.name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert path.read_bytes()==data,f'Existing evidence differs: {item.name}'
        else:path.write_bytes(data)
for rel in ('variant_records.jsonl','analysis/analysis.json'):
    data=gzip.decompress((SENS/(rel+'.gz')).read_bytes());path=SENS/rel
    if path.exists():assert path.read_bytes()==data,f'Existing evidence differs: {rel}'
    else:path.write_bytes(data)
assert hashlib.sha256((SENS/'variant_records.jsonl').read_bytes()).hexdigest()=='f594b44857b90ef30ebc2ce885012c62464cf308b600cf8b274a07e55b1d82b4'
print(json.dumps({'status':'restored_and_hash_verified','main_raw_files':len(manifest),'sensitivity_raw_files':len(sm),'main_records':1280,'sensitivity_records':160,'model_calls':0}))
