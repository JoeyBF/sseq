"""Rebuilds the full motivic product table from the h1-reduced one motivic_hpl writes, and
compares it with a full table: `motivic_table_rebuild.py REDUCED_DIR FULL_DIR`.

A product g * b for a basis vector b of the kernel of tau outside h1_indecomposables.csv is read
from b = sum of complement vectors + h1 * u, as g * b = sum g * (complement) + h1 * (g * u), with
g * u rebuilt in the tridegree below. tau^e c lies in weight w(c) - e.
"""
import csv,sys,collections,functools
sys.setrecursionlimit(100000)
red,full=sys.argv[1],sys.argv[2]
vec=lambda s: frozenset(tuple(map(int,t.split('^'))) for t in s.split()) if s else frozenset()
cls={int(r['id']):(int(r['n']),int(r['s']),int(r['w'])) for r in csv.DictReader(open(f'{red}/classes.csv'))}
basis=collections.defaultdict(list)
for r in csv.DictReader(open(f'{red}/torsion.csv')): basis[(int(r['n']),int(r['s']),int(r['w']))].append(vec(r['source']))
comp=collections.defaultdict(set)
for r in csv.DictReader(open(f'{red}/h1_indecomposables.csv')): comp[(int(r['n']),int(r['s']),int(r['w']))].add(int(r['index']))
def load(d):
    t={}
    for r in csv.DictReader(open(f'{d}/products.csv')):
        assert not r['index'].startswith('-1'), "off-basis row"
        t[(r['factor'],int(r['n']),int(r['s']),int(r['w']),int(r['index']))]=vec(r['product'])
    return t
R,F=load(red),load(full)
# distinct leading terms: the basis is independent
for tri,b in basis.items():
    lead=[max(v) for v in b]; assert len(set(lead))==len(lead),("dependent basis?",tri)
def echelon(rows):  # rows: list of (vector, tag); returns reducer giving tags summing to v
    piv={}
    for v,tag in rows:
        v=set(v); tags={tag}
        while v:
            m=max(v)
            if m in piv: v^=piv[m][0]; tags^=piv[m][1]
            else: piv[m]=(set(v),set(tags)); break
    def reduce(v):
        v=set(v); tags=set()
        while v:
            m=max(v)
            if m not in piv: return None
            v^=piv[m][0]; tags^=piv[m][1]
        return tags
    return reduce
coordsr={}
def coords(tri,v):
    if tri not in coordsr: coordsr[tri]=echelon([(b,i) for i,b in enumerate(basis[tri])])
    c=coordsr[tri](v); assert c is not None,("not torsion",tri); return c
def tri_of(v):
    k,e=next(iter(v)); n,s_,w=cls[k]; return (n,s_,w-e)
def h1(tri,v):
    out=set()
    for i in coords(tri,v): out^=R.get(('h1',)+tri+(i,),frozenset())
    return frozenset(out)
splitr={}
def split(tri):
    if tri not in splitr:
        lo=(tri[0]-1,tri[1]-1,tri[2]-1)
        rows=[(R[('h1',)+lo+(k,)],('u',k)) for k in range(len(basis.get(lo,[]))) if ('h1',)+lo+(k,) in R]
        rows+=[(basis[tri][j],('c',j)) for j in sorted(comp[tri])]
        splitr[tri]=echelon(rows)
    return splitr[tri]
@functools.lru_cache(None)
def prod(g,tri,i):
    if g=='h1' or i in comp[tri]: return R.get((g,)+tri+(i,),frozenset())
    tags=split(tri)(basis[tri][i]); assert tags is not None,("not spanned",g,tri,i)
    out=set(); lo=(tri[0]-1,tri[1]-1,tri[2]-1); u=set()
    for kind,k in tags:
        if kind=='c': out^=R.get((g,)+tri+(k,),frozenset())
        else: u^=prod(g,lo,k)
    if u: out^=h1(tri_of(frozenset(u)),frozenset(u))
    return frozenset(out)
factors=sorted({k[0] for k in F})
bad=n=0
for g in factors:
    for tri,b in basis.items():
        for i in range(len(b)):
            got=prod(g,tri,i); want=F.get((g,)+tri+(i,),frozenset()); n+=1
            if got!=want:
                bad+=1
                if bad<5: print("MISMATCH",g,tri,i,sorted(got),sorted(want))
print(f"{n} products checked over {len(factors)} factors, {bad} mismatches; reduced rows {len(R)}, full rows {len(F)}")
