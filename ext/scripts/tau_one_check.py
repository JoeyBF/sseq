"""Checks that Q-free data determines the tau = 1 map: `tau_one_check.py DIR MAXSTEM`, DIR written
by `examples/tau_one_export.rs`.

All B-linear chain maps chi : B (x)_A F -> (Gamma (x) P, Theta) with chi(h0^s) = 1 (x) gamma_0^[s] are
the solutions of one linear system over F_2 (B = A//E, the classical algebra with degrees doubled).
The tau = 1 image of a tau-free class y is y o chi; it is the same for every solution exactly when each
of its functionals lies in the row space, and it is the genuine one when B (x) phi' solves the system.
"""
import sys, collections, functools
D, N = sys.argv[1], int(sys.argv[2])

def deg(R):  # classical degree of Sq(R)
    return sum(r * ((1 << (i + 1)) - 1) for i, r in enumerate(R))

def norm(R):
    R = list(R)
    while R and R[-1] == 0: R.pop()
    return tuple(R)

@functools.lru_cache(None)
def milnor(R, S):
    """Sq(R) Sq(S) at p = 2, as a frozenset of R's (coefficient 1)."""
    R, S = list(R), list(S)
    rows, cols = len(R), len(S)
    out = collections.Counter()
    # x[i][j], i in 0..rows, j in 0..cols; row i>=1: sum_j 2^j x[i][j] = R[i-1]; col j>=1: sum_i x[i][j] = S[j-1]
    def rec(i, x):
        if i > rows:
            # row 0 determined by columns
            x0 = []
            for j in range(1, cols + 1):
                c = S[j - 1] - sum(x[ii][j] for ii in range(1, rows + 1))
                if c < 0: return
                x0.append(c)
            X = [[0] + x0] + x[1:]
            # T_n = sum_{i+j=n} x[i][j], coefficient = prod multinomial mod 2 (disjoint binary digits)
            T = []
            for n in range(1, rows + cols + 1):
                acc = 0; tot = 0
                for ii in range(0, n + 1):
                    j = n - ii
                    if ii <= rows and j <= cols and not (ii == 0 and j == 0):
                        v = X[ii][j]
                        if acc & v: return
                        acc |= v; tot += v
                T.append(tot)
            out[norm(T)] += 1
            return
        r = R[i - 1]
        # choose x[i][1..cols], x[i][0] = r - sum 2^j x[i][j] >= 0
        def rec_j(j, rem, row):
            if j > cols:
                rec(i + 1, x + [[rem] + row]); return
            for v in range(rem // (1 << j) + 1):
                rec_j(j + 1, rem - v * (1 << j), row + [v])
        rec_j(1, r, [])
    rec(1, [None])
    return frozenset(T for T, c in out.items() if c % 2)

@functools.lru_cache(None)
def basis(d):
    """Milnor basis Sq(R) of classical degree d."""
    out = []
    def rec(i, rem, R):
        w = (1 << (i + 1)) - 1
        if w > rem:
            if rem == 0: out.append(norm(R))
            return
        for r in range(rem // w + 1):
            rec(i + 1, rem - r * w, R + [r])
    rec(0, d, [])
    return out

level, cdeg = {}, {}
for l in open(f'{D}/cells.txt'):
    g, h, t = map(int, l.split()); level[g] = h; cdeg[g] = t
bycell = collections.defaultdict(list)
for g in level: bycell[level[g]].append(g)
theta = collections.defaultdict(list)
for l in open(f'{D}/theta.txt'):
    p = l.split(); R = norm(map(int, p[2].split(','))) if len(p) > 2 and p[2] else ()
    theta[int(p[0])].append((int(p[1]), R))
dF = collections.defaultdict(list); gens = collections.defaultdict(set)
for l in open(f'{D}/classical.txt'):
    s, t, z, t2, z2, *r = l.split()
    R = norm(map(int, r[0].split(','))) if r and r[0] else ()
    s, t, z, t2, z2 = map(int, (s, t, z, t2, z2))
    gens[s].add((t, z)); gens[s - 1].add((t2, z2))
    if all(x % 2 == 0 for x in R): dF[(s, t, z)].append((norm(x // 2 for x in R), (t2, z2)))
gens[0].add((0, 0))
chi0 = collections.defaultdict(set)
for l in open(f'{D}/phi_b.txt'):
    p = l.split(); s, t, z, g = map(int, p[:4]); R = norm(map(int, p[4].split(','))) if len(p) > 4 and p[4] else ()
    chi0[(s, t, z)] ^= {(R, g)}
classes = []
for l in open(f'{D}/classes.txt'):
    p = l.split(); h, t, w = map(int, p[:3])
    if p[3] == 'free' and h >= 1 and t - h <= N: classes.append((h, t, w, frozenset(map(int, p[4:]))))
def Mbasis(s, t):
    return [(R, g) for g in bycell[s] if t - cdeg[g] >= 0 and (t - cdeg[g]) % 2 == 0 for R in basis((t - cdeg[g]) // 2)]
def theta_of(R, g):
    out = set()
    for y, R2 in theta[g]:
        for T in milnor(R, R2): out ^= {(T, y)}
    return out
# unknowns: chi(z) in M_{s,t} for generators z of F_s (s >= 1, stem <= N), except anchors
Z = sorted((s, t, z) for s in gens for (t, z) in gens[s] if s >= 1 and t - s <= N)
fixed = {(0, 0, 0): {((), next(g for g in bycell[0] if cdeg[g] == 0))}}
for k in Z:
    if not dF[k]:
        s, t, _ = k
        assert t == s, k
        fixed[k] = {((), next(g for g in bycell[s] if cdeg[g] == s and not theta[g]))}
var = {}; cols = []
for k in Z:
    if k in fixed: continue
    for c in Mbasis(k[0], k[1]): var[(k, c)] = len(cols); cols.append((k, c))
rowid = {}; rows = []  # each equation: (bitmask over variables, constant)
def row(key):
    if key not in rowid: rowid[key] = len(rows); rows.append([0, 0])
    return rows[rowid[key]]
for k in Z:
    s, t, z = k
    # Theta chi(z)
    terms = []
    if k in fixed:
        for c in fixed[k]: terms.append((None, c))
    else:
        for c in Mbasis(s, t): terms.append((var[(k, c)], c))
    for v, (R, g) in terms:
        for e in theta_of(R, g):
            r = row((k, e))
            if v is None: r[1] ^= 1
            else: r[0] ^= 1 << v
    # + chi(d-bar z)
    for R2, z2 in dF[k]:
        k2 = (s - 1,) + z2
        if k2 in fixed:
            for (S, g) in fixed[k2]:
                for T in milnor(R2, S): r = row((k, (T, g))); r[1] ^= 1
        else:
            for c in Mbasis(s - 1, z2[0]):
                S, g = c
                for T in milnor(R2, S): r = row((k, (T, g))); r[0] ^= 1 << var[(k2, c)]
print(f"{len(cols)} unknowns, {len(rows)} equations")
# echelon form by highest set bit (sparse reduction); inconsistency = a zero row with constant 1
piv = {}
for mask, const in rows:
    while mask:
        p = mask.bit_length() - 1
        if p in piv: pm, pc = piv[p]; mask ^= pm; const ^= pc
        else: piv[p] = (mask, const); break
    else:
        assert const == 0, "inconsistent system: no Q-free chain map with these anchors"
print(f"solution space dimension {len(cols) - len(piv)}")
def image(chi, h, t, rep):
    return frozenset(z for z in gens[h] if z[0] == t and
                     sum(1 for R, g in chi.get((h,) + z, ()) if R == () and g in rep) % 2)
# the tau=1 image functional of class y at classical generator z: sum of the variables (z, ((), g)), g in rep
moving = 0; checked = 0
for (h, t, w, rep) in classes:
    for z in gens[h]:
        if z[0] != t: continue
        k = (h,) + z
        if k in fixed: continue
        mask = 0
        for g in rep:
            v = var.get((k, ((), g)))
            if v is not None: mask ^= 1 << v
        checked += 1
        while mask:
            p = mask.bit_length() - 1
            if p in piv: mask ^= piv[p][0]
            else: break
        if mask: moving += 1
print(f"EXACT: {moving} of {checked} image functionals vary over the solution space")
# chi0 must satisfy every equation (then the constant images are the genuine ones)
x0 = 0
for v, (k, c) in enumerate(cols):
    if c in chi0.get(k, ()): x0 |= 1 << v
anchors_ok = all(chi0[k] == fixed[k] for k in fixed if k != (0, 0, 0))
fails = sum(1 for mask, const in rows if bin(mask & x0).count('1') % 2 != const)
print(f"chi0: anchors {'agree' if anchors_ok else 'DIFFER'}, {fails} of {len(rows)} equations fail")
