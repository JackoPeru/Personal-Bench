from backend.core.catalog import generate_catalog,public_case,catalog_hash,reference_answer
from hashlib import sha256
import json

def canon(value):
 return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()
rows={}
for seed in [0,42,100,2027,99173]:
 rows[str(seed)]={}
 for case in generate_catalog(seed):
  rows[str(seed)][case['id']]={'public':canon(public_case(case)),'private':canon(case),'reference':sha256(reference_answer(case).encode()).hexdigest()}
print(json.dumps({'catalog':catalog_hash(100),'cases':rows},sort_keys=True))
