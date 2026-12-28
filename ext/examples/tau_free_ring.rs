//! The products of the $\tau$-free part of $\mathrm{Ext}_{A_\mathbb{C}}$, from classical products and the weight filtration.
//!
//! Inverting $\tau$ embeds $\mathrm{Ext}_{A_\mathbb{C}}$ modulo $\tau$-torsion in
//! $\mathrm{Ext}_A[\tau^{\pm 1}]$ as the lattice of the weight filtration
//! $F_w = T(\text{free classes of weight} \ge w)$ on classical Ext, so its products are classical
//! products, with the power of $\tau$ that the weights force. This reads $F$ off the images of the
//! classes at $\tau = 1$ and writes the products in a basis that only depends on $F$ and the saved
//! classical basis.

use std::{
    collections::{BTreeMap, HashMap},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

/// A vector in the classical Ext of one bidegree, over the duals of the saved generators: the
/// largest classical Ext in range has fewer than 64 dimensions.
type V = u64;

/// A bidegree `(stem, filtration)`.
type Ns = (i32, i32);

/// A basis element of classical Ext: `(stem, filtration, index)`.
type Basis = (i32, i32, usize);

/// The reduced echelon form of a span, keyed by pivot (the lowest set bit).
#[derive(Clone, Default)]
struct Echelon(BTreeMap<u32, V>);

impl Echelon {
    /// The echelon form of the span of `vs`.
    fn new(vs: impl IntoIterator<Item = V>) -> Self {
        let mut e = Self::default();
        for v in vs {
            e.insert(v);
        }
        e
    }

    /// `v` reduced against the rows.
    fn reduce(&self, mut v: V) -> V {
        for (&p, &r) in &self.0 {
            if v >> p & 1 == 1 {
                v ^= r;
            }
        }
        v
    }

    /// Adds `v` to the span; false if it was in it.
    fn insert(&mut self, v: V) -> bool {
        let v = self.reduce(v);
        if v == 0 {
            return false;
        }
        let p = v.trailing_zeros();
        for r in self.0.values_mut() {
            if *r >> p & 1 == 1 {
                *r ^= v;
            }
        }
        self.0.insert(p, v);
        true
    }

    /// The dimension of the span.
    fn dim(&self) -> usize {
        self.0.len()
    }
}

/// The combination of `rows` that gives `target`, as the indices of the rows, if any.
fn solve(rows: &[V], target: V) -> Option<Vec<usize>> {
    // Each reduced row carries the set of input rows it is the sum of.
    let mut piv: BTreeMap<u32, (V, Vec<u64>)> = BTreeMap::new();
    let words = rows.len().div_ceil(64).max(1);
    let xor = |a: &mut Vec<u64>, b: &[u64]| a.iter_mut().zip(b).for_each(|(x, y)| *x ^= y);
    for (k, &row) in rows.iter().enumerate() {
        let (mut v, mut c) = (row, vec![0u64; words]);
        c[k / 64] |= 1 << (k % 64);
        for (&p, (r, rc)) in &piv {
            if v >> p & 1 == 1 {
                v ^= r;
                xor(&mut c, rc);
            }
        }
        if v != 0 {
            let p = v.trailing_zeros();
            for (r, rc) in piv.values_mut() {
                if *r >> p & 1 == 1 {
                    *r ^= v;
                    xor(rc, &c);
                }
            }
            piv.insert(p, (v, c));
        }
    }
    let (mut t, mut c) = (target, vec![0u64; words]);
    for (&p, (r, rc)) in &piv {
        if t >> p & 1 == 1 {
            t ^= r;
            xor(&mut c, rc);
        }
    }
    (t == 0).then(|| {
        (0..rows.len())
            .filter(|&k| c[k / 64] >> (k % 64) & 1 == 1)
            .collect()
    })
}

/// Classical products: those of indecomposables by basis elements, as the ring export writes them,
/// and the others through decompositions.
struct Classical {
    indecomposable: Vec<Basis>,
    /// `(a, b) -> a b` for `a` indecomposable.
    products: HashMap<(Basis, Basis), V>,
    /// The products `a b` with `a` indecomposable landing in each bidegree.
    landing: HashMap<Ns, Vec<(Basis, Basis, V)>>,
    decompositions: HashMap<Basis, Option<Vec<(Basis, Basis)>>>,
    memo: HashMap<(Basis, Basis), Option<V>>,
}

impl Classical {
    /// Reads `indecomposables.csv` and `generator_products.csv` of a ring export, keeping products
    /// of stem at most `max_n`.
    fn read(dir: &Path, max_n: i32) -> anyhow::Result<Self> {
        let rows = |name: &str| -> anyhow::Result<Vec<String>> {
            let f = std::fs::File::open(dir.join(name))?;
            BufReader::new(f)
                .lines()
                .skip(1)
                .collect::<Result<_, _>>()
                .map_err(Into::into)
        };
        let int = |s: &str| -> anyhow::Result<i32> { Ok(s.trim().parse()?) };
        let mut indecomposable = Vec::new();
        for l in rows("indecomposables.csv")? {
            let f: Vec<&str> = l.split(',').collect();
            indecomposable.push((int(f[0])?, int(f[1])?, int(f[2])? as usize));
        }
        let (mut products, mut landing) = (HashMap::new(), HashMap::<Ns, Vec<_>>::new());
        for l in rows("generator_products.csv")? {
            // The product is `[c, ..]`, quoted when it has several entries.
            let at = l.find('[').ok_or_else(|| anyhow::anyhow!("{l}"))?;
            let (head, coeffs) = (l[..at].trim_end_matches(['"', ',']), &l[at + 1..]);
            let f: Vec<&str> = head.split(',').collect();
            let a = (int(f[0])?, int(f[1])?, int(f[2])? as usize);
            let b = (int(f[3])?, int(f[4])?, int(f[5])? as usize);
            if a.0 + b.0 > max_n {
                continue;
            }
            let mut v: V = 0;
            for (i, c) in coeffs.trim_end_matches(['"', ']']).split(',').enumerate() {
                if int(c)? % 2 == 1 {
                    v |= 1 << i;
                }
            }
            products.insert((a, b), v);
            landing
                .entry((a.0 + b.0, a.1 + b.1))
                .or_default()
                .push((a, b, v));
        }
        Ok(Self {
            indecomposable,
            products,
            landing,
            decompositions: HashMap::new(),
            memo: HashMap::new(),
        })
    }

    /// `x` as a sum of products `a b` of an indecomposable by a basis element, if it is one.
    fn decompose(&mut self, x: Basis) -> Option<Vec<(Basis, Basis)>> {
        if let Some(d) = self.decompositions.get(&x) {
            return d.clone();
        }
        let terms = self.landing.get(&(x.0, x.1)).map_or(&[][..], |v| &v[..]);
        let rows: Vec<V> = terms.iter().map(|t| t.2).collect();
        let d =
            solve(&rows, 1 << x.2).map(|ks| ks.iter().map(|&k| (terms[k].0, terms[k].1)).collect());
        self.decompositions.insert(x, d.clone());
        d
    }

    /// The product of two basis elements; `None` if a product it needs is out of range.
    fn basis_product(&mut self, x: Basis, y: Basis) -> Option<V> {
        let (x, y) = if (x.0 + x.1, x) <= (y.0 + y.1, y) {
            (x, y)
        } else {
            (y, x)
        };
        if let Some(&r) = self.memo.get(&(x, y)) {
            return r;
        }
        let r = if x.1 == 0 {
            Some(1 << y.2)
        } else if self.indecomposable.contains(&x) {
            Some(self.products.get(&(x, y)).copied().unwrap_or(0))
        } else {
            self.decompose(x).and_then(|pairs| {
                let mut out = 0;
                for (a, b) in pairs {
                    let by = self.basis_product(b, y)?;
                    out ^= self.times(a, (b.0 + y.0, b.1 + y.1), by);
                }
                Some(out)
            })
        };
        self.memo.insert((x, y), r);
        r
    }

    /// The indecomposable `a` times the element `v` of bidegree `ns`.
    fn times(&self, a: Basis, ns: Ns, v: V) -> V {
        (0..64)
            .filter(|i| v >> i & 1 == 1)
            .map(|i| {
                self.products
                    .get(&(a, (ns.0, ns.1, i)))
                    .copied()
                    .unwrap_or(0)
            })
            .fold(0, |x, y| x ^ y)
    }

    /// The product of elements `u` of bidegree `a` and `v` of bidegree `b`.
    fn product(&mut self, a: Ns, u: V, b: Ns, v: V) -> Option<V> {
        let mut out = 0;
        for i in (0..64).filter(|i| u >> i & 1 == 1) {
            for j in (0..64).filter(|j| v >> j & 1 == 1) {
                out ^= self.basis_product((a.0, a.1, i), (b.0, b.1, j))?;
            }
        }
        Some(out)
    }
}

/// The weight filtration of one bidegree: `F_w` for each weight `w` of a free class, by weight
/// from the highest.
struct Filtration(Vec<(i32, Echelon)>);

impl Filtration {
    /// The largest `w` with `v` in `F_w`.
    fn exact_weight(&self, v: V) -> Option<i32> {
        self.0
            .iter()
            .find(|(_, e)| e.reduce(v) == 0)
            .map(|(w, _)| *w)
    }

    /// The number of basis elements of weight `w`: `dim F_w - dim F_(w+1)`.
    fn graded(&self, w: i32) -> usize {
        let i = self.0.iter().position(|(x, _)| *x == w).unwrap();
        self.0[i].1.dim() - if i == 0 { 0 } else { self.0[i - 1].1.dim() }
    }

    /// `F_(w+1)`, the part of higher weight.
    fn above(&self, w: i32) -> Echelon {
        self.0
            .iter()
            .rev()
            .find(|(x, _)| *x > w)
            .map_or_else(Echelon::default, |(_, e)| e.clone())
    }
}

/// A basis element of the $\tau$-free part: its weight and its image at $\tau = 1$.
type Generator = (i32, V);

/// The basis of each bidegree: with `seed`, each weight's elements are first the products of
/// earlier generators by h_0, h_1, .. and then by those of every bidegree by filtration and stem,
/// that are new modulo the higher weights and the elements already chosen; then the rows of the
/// echelon form of `F_w`. Without `seed`, a bidegree's basis depends on its own filtration only.
fn seeded_basis(
    filtrations: &BTreeMap<Ns, Filtration>,
    classical: &mut Classical,
    seed: bool,
) -> BTreeMap<Ns, Vec<Generator>> {
    let mut order: Vec<Ns> = (0..8).map(|j| ((1 << j) - 1, 1)).collect();
    let mut rest: Vec<Ns> = filtrations
        .keys()
        .copied()
        .filter(|b| !order.contains(b))
        .collect();
    rest.sort_by_key(|&(n, s)| (s, n));
    order.extend(rest);
    if !seed {
        order.clear();
    }
    let mut by_s: Vec<Ns> = filtrations.keys().copied().collect();
    by_s.sort_by_key(|&(n, s)| (s, n));
    let mut basis: BTreeMap<Ns, Vec<Generator>> = BTreeMap::new();
    for ns in by_s {
        let filt = &filtrations[&ns];
        let mut chosen: BTreeMap<i32, Echelon> = BTreeMap::new();
        let mut rows: Vec<Generator> = Vec::new();
        let mut offer = |w: i32, v: V, chosen: &mut BTreeMap<i32, Echelon>| {
            let here = chosen.entry(w).or_default();
            if here.dim() >= filt.graded(w) {
                return;
            }
            let mut span = filt.above(w);
            here.0.values().for_each(|&r| {
                span.insert(r);
            });
            if span.insert(v) {
                here.insert(v);
                rows.push((w, v));
            }
        };
        for &f in &order {
            let src = (ns.0 - f.0, ns.1 - f.1);
            let (Some(bf), Some(bs)) = (basis.get(&f), basis.get(&src)) else {
                continue;
            };
            let (bf, bs) = (bf.clone(), bs.clone());
            for &(_, u) in &bf {
                for &(_, x) in &bs {
                    if let Some(v) = classical.product(f, u, src, x).filter(|&v| v != 0) {
                        if let Some(w) = filt.exact_weight(v) {
                            offer(w, v, &mut chosen);
                        }
                    }
                }
            }
        }
        for (w, e) in &filt.0 {
            for &r in e.0.values() {
                offer(*w, r, &mut chosen);
            }
        }
        // Order by pivot after reducing from the highest weight down.
        rows.sort_by_key(|&(w, _)| -w);
        let mut piv: BTreeMap<u32, Generator> = BTreeMap::new();
        let mut span = Echelon::default();
        for (w, v) in rows {
            let x = span.reduce(v);
            span.insert(v);
            piv.insert(x.trailing_zeros(), (w, v));
        }
        basis.insert(ns, piv.into_values().collect());
    }
    basis
}

/// Usage: `tau_free_ring <classical ring dir> <images csv> <max stem> <out dir>`.
///
/// The ring dir is a ring export (`indecomposables.csv`, `generator_products.csv`); the images
/// are `motivic_to_classical`'s output or `motivic_ring`'s `classical.csv`, with an empty image
/// exactly for the $\tau$-torsion classes. Writes `basis.csv`, `n,s,i,w,image` (the image at
/// $\tau = 1$, as the indices of the duals it is the sum of), and `products.csv`,
/// `n1,s1,i1,w1,n2,s2,i2,w2,n,s,product`, each unordered pair of generators with a non-zero
/// product once, `product` listing `i:k` for $\tau^k$ times generator `i`.
///
/// `UNKNOWN=<csv>` lists the bidegrees `stem,filtration` whose filtration is not known (the images
/// then need only span the right filtration elsewhere): products landing there are written to
/// `unknown_products.csv` instead, those of generators there are absent, and the basis is not
/// seeded, since seeding would draw on them.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let ring = PathBuf::from(&args[1]);
    let images = PathBuf::from(&args[2]);
    let max_n: i32 = args[3].parse()?;
    let out = PathBuf::from(&args[4]);
    std::fs::create_dir_all(&out)?;
    let mut classical = Classical::read(&ring, max_n)?;
    let mut free: BTreeMap<Ns, Vec<(i32, V)>> = BTreeMap::new();
    for l in BufReader::new(std::fs::File::open(&images)?)
        .lines()
        .skip(1)
    {
        let l = l?;
        let f: Vec<&str> = l.split(',').collect();
        let (n, s, w): (i32, i32, i32) = (f[0].parse()?, f[1].parse()?, f[2].parse()?);
        let v = f[4]
            .split_whitespace()
            .map(str::parse::<u32>)
            .try_fold(0, |v, i| i.map(|i| v ^ 1 << i))?;
        if s > 0 && n <= max_n && v != 0 {
            free.entry((n, s)).or_default().push((w, v));
        }
    }
    let filtrations: BTreeMap<Ns, Filtration> = free
        .iter()
        .map(|(&ns, lst)| {
            let mut ws: Vec<i32> = lst.iter().map(|x| x.0).collect();
            ws.sort_unstable_by(|a, b| b.cmp(a));
            ws.dedup();
            let steps = ws
                .into_iter()
                .map(|w| {
                    (
                        w,
                        Echelon::new(lst.iter().filter(|x| x.0 >= w).map(|x| x.1)),
                    )
                })
                .collect();
            (ns, Filtration(steps))
        })
        .collect();
    let unknown: Option<std::collections::HashSet<Ns>> = match std::env::var("UNKNOWN") {
        Ok(path) => {
            let mut set = std::collections::HashSet::new();
            for l in BufReader::new(std::fs::File::open(path)?).lines().skip(1) {
                let l = l?;
                let (n, s) = l.split_once(',').ok_or_else(|| anyhow::anyhow!("{l}"))?;
                set.insert((n.parse()?, s.parse()?));
            }
            Some(set)
        }
        Err(_) => None,
    };
    let basis = seeded_basis(&filtrations, &mut classical, unknown.is_none());

    let mut f = BufWriter::new(std::fs::File::create(out.join("basis.csv"))?);
    writeln!(f, "n,s,i,w,image")?;
    for (&(n, s), b) in &basis {
        for (i, &(w, v)) in b.iter().enumerate() {
            let image: Vec<String> = (0..64)
                .filter(|k| v >> k & 1 == 1)
                .map(|k| k.to_string())
                .collect();
            writeln!(f, "{n},{s},{i},{w},{}", image.join(" "))?;
        }
    }
    drop(f);

    let top: HashMap<i32, i32> = basis.keys().fold(HashMap::new(), |mut m, &(n, s)| {
        let e = m.entry(n).or_insert(s);
        *e = (*e).max(s);
        m
    });
    let gens: Vec<(Ns, usize)> = basis
        .iter()
        .flat_map(|(&ns, b)| (0..b.len()).map(move |i| (ns, i)))
        .collect();
    let mut f = BufWriter::new(std::fs::File::create(out.join("products.csv"))?);
    writeln!(f, "n1,s1,i1,w1,n2,s2,i2,w2,n,s,product")?;
    let mut lost = BufWriter::new(std::fs::File::create(out.join("unknown_products.csv"))?);
    writeln!(lost, "n1,s1,i1,n2,s2,i2,n,s")?;
    let (mut nonzero, mut jumps, mut mixed, mut unread) = (0usize, 0usize, 0usize, 0usize);
    for (a, &(x, i)) in gens.iter().enumerate() {
        for &(y, j) in &gens[a..] {
            let ns = (x.0 + y.0, x.1 + y.1);
            if ns.0 > max_n || top.get(&ns.0).is_none_or(|&t| ns.1 > t) {
                continue;
            }
            let ((w1, u), (w2, v)) = (basis[&x][i], basis[&y][j]);
            let Some(p) = classical.product(x, u, y, v).filter(|&p| p != 0) else {
                continue;
            };
            if unknown.as_ref().is_some_and(|u| u.contains(&ns)) {
                unread += 1;
                writeln!(
                    lost,
                    "{},{},{i},{},{},{j},{},{}",
                    x.0, x.1, y.0, y.1, ns.0, ns.1
                )?;
                continue;
            }
            let target = basis
                .get(&ns)
                .ok_or_else(|| anyhow::anyhow!("{x:?}*{y:?} lands where nothing is free"))?;
            let rows: Vec<V> = target.iter().map(|g| g.1).collect();
            let terms = solve(&rows, p).ok_or_else(|| anyhow::anyhow!("{x:?}*{y:?} not in F"))?;
            let powers: Vec<i32> = terms.iter().map(|&k| target[k].0 - w1 - w2).collect();
            anyhow::ensure!(
                powers.iter().all(|&k| k >= 0),
                "{x:?}*{y:?}: negative power"
            );
            nonzero += 1;
            if powers.iter().any(|&k| k > 0) {
                if powers.iter().all(|&k| k == powers[0]) {
                    jumps += 1;
                } else {
                    mixed += 1;
                }
            }
            let product: Vec<String> = terms
                .iter()
                .zip(&powers)
                .map(|(k, e)| format!("{k}:{e}"))
                .collect();
            writeln!(
                f,
                "{},{},{i},{w1},{},{},{j},{w2},{},{},{}",
                x.0,
                x.1,
                y.0,
                y.1,
                ns.0,
                ns.1,
                product.join(" ")
            )?;
        }
    }
    eprintln!(
        "{} generators, {nonzero} non-zero products: {jumps} by a single power of tau, {mixed} with \
         several; {unread} landing where the filtration is not known",
        gens.len()
    );
    Ok(())
}
