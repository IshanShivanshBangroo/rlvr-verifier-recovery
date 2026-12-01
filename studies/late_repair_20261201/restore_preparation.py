"""Restore exact frozen JSON bytes from the retained compressed copies."""
import gzip
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent/'prepared'
frozen=json.loads((root/'FREEZE.json').read_text())
for name,key in [('holdout.json','holdout_sha256'),('excluded_operand_pairs.json','excluded_pairs_sha256')]:
    data=gzip.decompress((root/(name+'.gz')).read_bytes())
    assert hashlib.sha256(data).hexdigest()==frozen[key], name+' differs from frozen hash'
    target=root/name
    if target.exists():
        assert target.read_bytes()==data, 'Existing '+name+' differs; refusing overwrite'
    else:
        target.write_bytes(data)
    print(name, len(data), frozen[key])
