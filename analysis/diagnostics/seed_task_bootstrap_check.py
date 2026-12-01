"""Seed-vs-task uncertainty check for the #113 statistics plan (RESEARCH_LOG #116).

Usage: python analysis/diagnostics/seed_task_bootstrap_check.py <scores_dir>
<scores_dir> holds <run>_tests_per_sample.jsonl for M0, M4, M5, M6, M5_s43, M5_s44
(card A: s3://<results-bucket>/A/results/scores/). Diagnostic only; not the final analysis.
"""
import os, sys
import json,collections,random
os.chdir(sys.argv[1])
random.seed(0)
def rates(run):
  r=collections.defaultdict(lambda: collections.defaultdict(list))
  for l in open(f'{run}_tests_per_sample.jsonl'):
    d=json.loads(l); r[d['benchmark']][d['id']].append(d['status']=='passed')
  return {b:{t:sum(v)/len(v) for t,v in ts.items()} for b,ts in r.items()}
runs=['M0','M4','M5','M6','M5_s43','M5_s44']
R={x:rates(x) for x in runs}
B=4000
def ci(xs):
  xs=sorted(xs); return xs[int(.025*len(xs))]*100, xs[int(.975*len(xs))]*100
for b in ['humanevalfix_java','humaneval_java_java']:
  T=sorted(R['M0'][b]); n=len(T); print(f'\n== {b} ({n} tasks)')
  m0=[R['M0'][b][t] for t in T]
  for x in runs[1:]:
    d=[R[x][b][t]-R['M0'][b][t] for t in T]
    boots=[sum(d[random.randrange(n)] for _ in range(n))/n for _ in range(B)]
    w=sum(1 for v in d if v>0); l=sum(1 for v in d if v<0)
    lo,hi=ci(boots); print(f'{x:8s} vs M0: {sum(d)/n*100:+5.1f} pp  95% CI [{lo:+5.1f}, {hi:+5.1f}]  width {hi-lo:4.1f}  better/worse/tied tasks {w}/{l}/{n-w-l}')
  # seed-level: M5 seeds vs M0, hierarchical (resample seeds and tasks)
  S=['M5','M5_s43','M5_s44']
  boots=[]
  for _ in range(B):
    ss=[random.choice(S) for _ in S]; ts=[random.choice(T) for _ in T]
    boots.append(sum(sum(R[s][b][t] for s in ss)/3 - R['M0'][b][t] for t in ts)/n)
  lo,hi=ci(boots); mean=sum(sum(R[s][b][t] for s in S)/3-R['M0'][b][t] for t in T)/n*100
  print(f'M5 3-seed mean vs M0 (hierarchical seed+task): {mean:+5.1f} pp CI [{lo:+5.1f}, {hi:+5.1f}]')
  # seed-to-seed: M5 vs M5_s43 using task bootstrap only -> shows if task bootstrap would call seeds "different"
  d=[R['M5'][b][t]-R['M5_s43'][b][t] for t in T]
  boots=[sum(d[random.randrange(n)] for _ in range(n))/n for _ in range(B)]
  lo,hi=ci(boots); print(f'M5 seed42 vs seed43 (same config!), task bootstrap: {sum(d)/n*100:+5.1f} CI [{lo:+5.1f}, {hi:+5.1f}]')
  ties=sum(1 for t in T if R['M0'][b][t] in (0,1) and R['M5'][b][t]==R['M0'][b][t]); print(f'tasks tied at 0 or 20/20 (M0 vs M5): {ties}')
