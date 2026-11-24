from backend.core.catalog import generate_catalog,public_case
import json,sys
items={c['id']:public_case(c) for c in generate_catalog(100) if c['id'] in {'L07','R19'}}
print(json.dumps(items,ensure_ascii=False,sort_keys=True,indent=2))
