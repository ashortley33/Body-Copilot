"""Restore the included CSVs exactly; never overwrite a locally changed file."""
from pathlib import Path
import gzip
import hashlib
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'compressed_data_manifest.json').read_text())
for item in manifest['files']:
    source, target = root / item['compressed'], root / item['output']
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError(f'{target.name} differs from the saved version. Preserve or move your edited file before restoring.')
        print(f'Verified existing {item["output"]}')
        continue
    contents = gzip.decompress(source.read_bytes())
    assert len(contents) == item['bytes']
    assert hashlib.sha256(contents).hexdigest() == item['sha256']
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)
    print(f'Restored {item["output"]}')
print('All included CSVs match the verified experiment.')
