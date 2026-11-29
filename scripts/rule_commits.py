"""Appendix C, step 1: the commit that added each 'fixed before' rule block. Usage: python scripts/rule_commits.py scripts/<name>.py ..."""
import subprocess,sys,re,json
from pathlib import Path
def git(*a):return subprocess.run(['git',*a],capture_output=True,text=True).stdout
out={}
for f in sys.argv[1:]:
    commits=git('log','--reverse','-S','fixed before','--format=%h %aI','--',f).split('\n')
    rows=[];prev=0
    for c in filter(None,commits):
        h,date=c.split();text=git('show',f'{h}:{f}');n=text.lower().count('fixed before')
        for k in range(prev,n):rows.append((k+1,h,date[:16]))
        prev=max(prev,n)
    cur=open(f).read().split('\n');heads=[]
    for i,l in enumerate(cur):
        if 'fixed before' in l.lower():
            j=i
            while j>0 and cur[j-1].strip() and not cur[j].startswith(('Phase','Stage','Part','Study','Item','Pilot','Step')):j-=1
            heads.append(' '.join(cur[j].split())[:70])
    out[f]=[(k,h,d,heads[k-1] if k-1<len(heads) else '?') for k,h,d in rows]
    for r in out[f]:print(f'{f.split("/")[-1]:28s} block {r[0]:2d} {r[1]} {r[2]}  | {r[3]}')
Path('research/results/appendix_c').mkdir(parents=True,exist_ok=True);json.dump(out,open('research/results/appendix_c/rule_commits.json','w'))
