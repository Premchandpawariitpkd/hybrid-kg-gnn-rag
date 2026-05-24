import json

with open('archive/evaluation/v1_hybrid/new_eval_200_merged_hybrid_results.json', encoding='utf-8') as f:
    v1 = json.load(f)
with open('evaluation/v4/results.json', encoding='utf-8') as f:
    v4 = json.load(f)
with open('v4/demo/llm_only_results.json', encoding='utf-8') as f:
    lo = json.load(f)

def cat_breakdown(results, hit_key='answer_hit'):
    cats = {}
    for q in results:
        cat = q['id'][:2]
        cats.setdefault(cat, [0, 0])
        cats[cat][1] += 1
        if q.get(hit_key):
            cats[cat][0] += 1
    return cats

cats1 = cat_breakdown(v1['results'], 'answer_hit')
cats4 = cat_breakdown(v4.get('per_question', []), 'hit_at_1')
catsL = cat_breakdown(lo if isinstance(lo, list) else lo.get('results', lo.get('per_question', [])), 'hit_at_1')

total1 = sum(v[0] for v in cats1.values())
total4 = sum(v[0] for v in cats4.values())
totalL = sum(v[0] for v in catsL.values())
n = 200

print(f"{'Cat':<5} {'V1 Hybrid':>12} {'V4 GNN+LLM':>12} {'LLM-Only':>12}")
print("-" * 45)
for c in sorted(set(list(cats1)+list(cats4)+list(catsL))):
    h1, n1 = cats1.get(c, [0,0])
    h4, n4 = cats4.get(c, [0,0])
    hL, nL = catsL.get(c, [0,0])
    p1 = f"{h1}/{n1} ({h1/n1*100:.0f}%)" if n1 else "-"
    p4 = f"{h4}/{n4} ({h4/n4*100:.0f}%)" if n4 else "-"
    pL = f"{hL}/{nL} ({hL/nL*100:.0f}%)" if nL else "-"
    print(f"{c:<5} {p1:>12} {p4:>12} {pL:>12}")

print("-" * 45)
p1t = f"{total1}/{n} ({total1/n*100:.1f}%)"
p4t = f"{total4}/200 ({total4/200*100:.1f}%)" if cats4 else f"- ({v4.get('hit_at_1',0)*100:.1f}%)"
pLt = f"{totalL}/200 ({totalL/200*100:.1f}%)"
print(f"{'TOTAL':<5} {p1t:>12} {p4t:>12} {pLt:>12}")
