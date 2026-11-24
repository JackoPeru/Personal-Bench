from __future__ import annotations
import importlib.util, sys, hashlib, json, time
from pathlib import Path
root=Path.cwd()
archive=root/'benchmark/archives/noema-v2.0-seed100/benchmark'
output={}
for category,prefix,count in [('reasoning','R',20),('programming','P',20),('debugging','D',15),('agentic','A',15),('long_context','L',15),('reliability','F',10),('instruction_following','I',5)]:
    start=time.perf_counter()
    source=archive/f'{category}.py'
    alias=f'_noema_v2_archive_{category}'
    spec=importlib.util.spec_from_file_location(alias,source)
    module=importlib.util.module_from_spec(spec)
    sys.modules[alias]=module
    spec.loader.exec_module(module)
    rows=[]
    for case in module.generate(100):
        if case['id'][:1] != prefix: raise AssertionError(case['id'])
        extra={k:len(v) for k,v in case.items() if k in {'_tests','_hidden_tests','_public_tests'} and isinstance(v,list)}
        rows.append({'id':case['id'],'title':case['title'],'version':case['version'],'difficulty':case['difficulty'],'prompt_sha256':hashlib.sha256(case['prompt'].encode('utf-8')).hexdigest(),'prompt_bytes':len(case['prompt'].encode('utf-8')),'metadata':case.get('metadata',{}),'private_case_sizes':extra})
    if len(rows)!=count: raise AssertionError((category,len(rows)))
    output[category]=rows
    print(f'{category}: {len(rows)} archived cases, {time.perf_counter()-start:.2f}s',flush=True)
dest=root/'benchmark/archives/noema-v2.0-seed100/public-fingerprints-seed100.json'
dest.write_text(json.dumps(output,ensure_ascii=False,sort_keys=True,indent=2),encoding='utf-8')
print('BASELINE_V2_PUBLIC_HASH='+hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
