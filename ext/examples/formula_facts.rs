//! Scratch: checks three claimed facts about A_C against the motivic Milnor engine.

use std::collections::BTreeSet;

use algebra::{
    Algebra, MilnorAlgebra, MotivicMilnorAlgebra,
    milnor_algebra::{MilnorBasisElement, PPart},
    motivic::milnor::{Dual, Monomial},
};
use fp::{prime::TWO, vector::FpVector};

/// Degree of P(R) in A_C (twice the classical degree).
fn pdeg(r: &[u32]) -> i32 {
    2 * r.iter().enumerate().map(|(i, &x)| x as i32 * ((1 << (i + 1)) - 1)).sum::<i32>()
}

fn qdeg(e: u32) -> i32 {
    (0..32).filter(|i| e >> i & 1 == 1).map(|i| (1 << (i + 1)) - 1).sum()
}

struct Ctx {
    eng: MotivicMilnorAlgebra,
    cl: MilnorAlgebra,
}

type Set = BTreeSet<(i32, usize)>;

fn toggle(s: &mut Set, x: (i32, usize)) {
    if !s.remove(&x) {
        s.insert(x);
    }
}

impl Ctx {
    fn idx(&self, q: u32, r: &[u32]) -> (i32, usize) {
        let p: PPart = PPart::from_slice(&r.iter().map(|&x| x as _).collect::<Vec<_>>());
        let d = qdeg(q) + pdeg(r);
        let m = Dual(Monomial::new(q, p));
        (d, self.eng.index_of(d, &m).unwrap_or_else(|| panic!("no {q} {r:?}")))
    }
    /// a·b with `flip` swapping the engine's arguments.
    fn mul(&self, a: (i32, usize), b: (i32, usize), flip: bool) -> Set {
        let (x, y) = if flip { (b, a) } else { (a, b) };
        let mut out = Set::new();
        for i in self.eng.product_indexed(x.0, x.1, y.0, y.1) {
            toggle(&mut out, (a.0 + b.0, i));
        }
        out
    }
    /// Classical Sq(A)Sq(B) as a list of exponent vectors.
    fn classical(&self, a: &[u32], b: &[u32]) -> Vec<Vec<u32>> {
        let el = |r: &[u32]| {
            let mut e = MilnorBasisElement {
                q_part: 0,
                p_part: PPart::from_slice(&r.iter().map(|&x| x as _).collect::<Vec<_>>()),
                degree: 0,
            };
            self.cl.compute_degree(&mut e);
            (e.degree, self.cl.basis_element_to_index(&e))
        };
        let ((da, ia), (db, ib)) = (el(a), el(b));
        let mut v = FpVector::new(TWO, self.cl.dimension(da + db));
        self.cl.multiply_basis_elements(v.as_slice_mut(), 1, da, ia, db, ib);
        v.iter_nonzero()
            .map(|(i, _)| self.cl.basis_element_from_index(da + db, i).p_part.iter().map(|x| x as u32).collect())
            .collect()
    }
}

/// All exponent vectors of classical degree at most `max` (for P: A_C degree at most 2 max).
fn exps(max: i32) -> Vec<Vec<u32>> {
    let mut out = vec![vec![]];
    let mut frontier = vec![vec![]];
    while let Some(r) = frontier.pop() {
        for i in 0..6 {
            let mut s: Vec<u32> = r.clone();
            if s.len() <= i {
                s.resize(i + 1, 0);
            }
            s[i] += 1;
            if pdeg(&s) <= 2 * max && !out.contains(&s) {
                out.push(s.clone());
                frontier.push(s);
            }
        }
    }
    out
}

fn sub(r: &[u32], s: &[u32]) -> Option<Vec<u32>> {
    let n = r.len().max(s.len());
    let g = |v: &[u32], i: usize| v.get(i).copied().unwrap_or(0);
    let mut out: Vec<u32> = (0..n).map(|i| g(r, i).checked_sub(g(s, i))).collect::<Option<_>>()?;
    while out.last() == Some(&0) {
        out.pop();
    }
    Some(out)
}

fn trim(mut v: Vec<u32>) -> Vec<u32> {
    while v.last() == Some(&0) {
        v.pop();
    }
    v
}

fn main() {
    let max: i32 = std::env::args().nth(1).map_or(24, |x| x.parse().unwrap());
    let c = Ctx { eng: MotivicMilnorAlgebra::new(), cl: MilnorAlgebra::new(TWO, false) };
    c.eng.compute_basis(2 * max + 64);
    c.cl.compute_basis(2 * max + 2);
    let es = exps(max);
    // Fact (b), both orders.
    for flip in [false, true] {
        let (mut ok, mut bad) = (0, 0);
        for r in &es {
            for k in 0..4u32 {
                if pdeg(r) + qdeg(1 << k) > 2 * max + 40 {
                    continue;
                }
                let lhs = c.mul(c.idx(0, r), c.idx(1 << k, &[]), flip);
                let mut rhs = c.mul(c.idx(1 << k, &[]), c.idx(0, r), flip);
                for j in 1..6usize {
                    let mut e = vec![0; j];
                    e[j - 1] = 1 << k;
                    if let Some(rest) = sub(r, &e) {
                        if k as usize + j < 8 {
                            for x in c.mul(c.idx(1 << (k + j as u32), &[]), c.idx(0, &rest), flip) {
                                toggle(&mut rhs, x);
                            }
                        }
                    }
                }
                if lhs == rhs { ok += 1 } else { bad += 1 }
            }
        }
        println!("(b) P(R)Q_k = Q_k P(R) + sum Q_(k+j) P(R - 2^k e_j), flip={flip}: {ok} hold, {bad} fail");
    }
    // Which order is the basis? Q^E . P(R) vs the basis element (E, R).
    for flip in [false, true] {
        let mut ok = 0;
        let mut bad = 0;
        for r in es.iter().filter(|r| pdeg(r) <= 2 * max) {
            for e in 1..16u32 {
                let p = c.mul(c.idx(e, &[]), c.idx(0, r), flip);
                if p == Set::from([c.idx(e, r)]) { ok += 1 } else { bad += 1 }
            }
        }
        println!("basis (E,R) = Q^E.P(R), flip={flip}: {ok} hold, {bad} fail");
    }
    for flip in [false, true] {
        // Fact (a) and (c).
        let (mut a_ok, mut a_bad, mut c_ok, mut c_bad) = (0, 0, 0, 0);
        for r in &es {
            for s in &es {
                if pdeg(r) + pdeg(s) > 2 * max {
                    continue;
                }
                let lhs = c.mul(c.idx(0, r), c.idx(0, s), flip);
                let dbl = |v: &[u32]| v.iter().map(|x| 2 * x).collect::<Vec<_>>();
                // (a)
                let mut a = Set::new();
                for t in c.classical(&dbl(r), &dbl(s)) {
                    let e: u32 = t.iter().enumerate().filter(|(_, x)| *x % 2 == 1).map(|(i, _)| 1 << i).sum();
                    let half = trim(t.iter().map(|x| x / 2).collect());
                    for x in c.mul(c.idx(e, &[]), c.idx(0, &half), flip) {
                        toggle(&mut a, x);
                    }
                }
                if a == lhs { a_ok += 1 } else { a_bad += 1 }
                // (c)
                let mut cc = Set::new();
                for r1 in es.iter().filter(|x| sub(r, x).is_some()) {
                    for s1 in es.iter().filter(|x| sub(s, x).is_some()) {
                        let (r2, s2) = (sub(r, r1).unwrap(), sub(s, s1).unwrap());
                        let cs: Vec<u32> = c
                            .classical(&dbl(r1), &dbl(s1))
                            .into_iter()
                            .filter(|t| t.iter().all(|&x| x <= 1))
                            .map(|t| t.iter().enumerate().filter(|(_, x)| **x == 1).map(|(i, _)| 1u32 << i).sum())
                            .collect();
                        for e in cs {
                            for u in c.classical(&r2, &s2) {
                                for x in c.mul(c.idx(e, &[]), c.idx(0, &trim(u)), flip) {
                                    toggle(&mut cc, x);
                                }
                            }
                        }
                    }
                }
                if cc == lhs { c_ok += 1 } else { c_bad += 1 }
            }
        }
        println!("flip={flip}: (a) {a_ok} hold, {a_bad} fail; (c) {c_ok} hold, {c_bad} fail");
    }
}
