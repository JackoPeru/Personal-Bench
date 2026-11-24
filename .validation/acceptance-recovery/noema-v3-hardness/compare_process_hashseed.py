from backend.core.catalog import generate_catalog,public_case,catalog_hash
import hashlib,json,os
from pathlib import Path
rows={}
for c in generate_catalog(100):
 p=json.dumps(public_case(c),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
 rows[c['id']]=hashlib.sha256(p).hexdigest()
print(json.dumps({'hashseed':os.environ.get('PYTHONHASHSEED','random'),'catalog':catalog_hash(100),'prompts':rows},sort_keys=True))
