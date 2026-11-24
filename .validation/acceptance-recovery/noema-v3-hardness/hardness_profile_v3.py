"""CPU-only NOEMA v3 quality profile; never runs untrusted Python on host."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time
from backend.core.catalog import generate_catalog, reference_answer, grade_case, public_case, catalog_hash

ROOT=Path(__file__).resolve().parents[3]
OLD=json.loads((ROOT/'benchmark/archives/noema-v2.0-seed100/public-fingerprints-seed100.json').read_text('utf-8'))
OLD={row['id']:row for rows in OLD.values() for row in rows}


def main():
    t0=time.perf_counter()
    rows=[]
    results_by_seed={}
    status_buckets=Counter()
    for seed in (0,42,100,2027,99173):
        generated=generate_catalog(seed)
        passed=0
        for case in generated:
            ref=reference_answer(case)
            if case['category'] in ('programming','debugging'):
                import ast
                ast.parse(ref)
            else:
                verdict=grade_case(case,ref)
                if verdict.get('status')!='graded' or verdict.get('score')!=1:
                    raise AssertionError(('oracle reference failure',case['id'],seed,verdict))
                passed+=1
            if seed==100:
                visible=public_case(case)
                prompt=visible['prompt'].encode('utf-8')
                old=OLD[case['id']]
                rows.append({
                    'id':case['id'], 'category':case['category'], 'version':case['version'],
                    'difficulty':case['difficulty'],
                    'old_prompt_bytes':old['prompt_bytes'], 'new_prompt_bytes':len(prompt),
                    'prompt_ratio':round(len(prompt)/max(1,old['prompt_bytes']),3),
                    'prompt_changed':hashlib.sha256(prompt).hexdigest()!=old['prompt_sha256'],
                    'private_test_counts':{k:len(case[k]) for k in ('_tests','_hidden_tests','_public_tests') if isinstance(case.get(k),list)},
                    'complexity':case.get('_complexity'),
                    'nominal_target_tokens':visible.get('metadata',{}).get('target_tokens'),
                    'reference_is_nonempty':bool(ref.strip()),
                })
                if case['category']=='reliability' and isinstance(case.get('_oracle'),dict):
                    status_buckets[str(case['_oracle'].get('status','unknown'))]+=1
        results_by_seed[str(seed)]={'noncoding_reference_passed':passed,'coding_source_parsed':len(generated)-passed}
    assert len(rows)==100
    categories=Counter(r['category'] for r in rows)
    changed=sum(r['prompt_changed'] for r in rows)
    assert changed==100, f'{changed}/100 prompts changed'
    assert all(r['version']=='3.0' for r in rows)
    assert all(r['difficulty'] in ('expert','very_hard') for r in rows)
    report={
        'version':'3.0', 'dataset_sha256':catalog_hash(100),
        'cases':len(rows), 'modified_prompt_count':changed,
        'category_counts':dict(sorted(categories.items())),
        'reference_validation':results_by_seed,
        'reliability_status_distribution_seed100':dict(status_buckets),
        'prompt_byte_ratio_by_category':{c:round(statistics.mean(row['prompt_ratio'] for row in rows if row['category']==c),3) for c in categories},
        'total_generation_seconds':round(time.perf_counter()-t0,3),
        'case_metrics':rows,
    }
    destination=Path(__file__).with_name('hardness-profile-seed100.json')
    destination.write_text(json.dumps(report,indent=2,ensure_ascii=False,sort_keys=True),encoding='utf-8')
    print('V3_ALL_CASES='+str(len(rows)))
    print('V3_CHANGED_PROMPTS='+str(changed))
    print('V3_CATEGORIES='+json.dumps(report['category_counts'],sort_keys=True))
    print('V3_REFERENCE_BY_SEED='+json.dumps(results_by_seed,sort_keys=True))
    print('V3_PROMPT_BYTE_RATIOS='+json.dumps(report['prompt_byte_ratio_by_category'],sort_keys=True))
    print('V3_PROFILE_PATH='+str(destination))

if __name__=='__main__':main()

