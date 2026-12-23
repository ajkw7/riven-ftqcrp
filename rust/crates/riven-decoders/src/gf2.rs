//! Linear algebra over GF(2) on bit-packed rows.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitMatrix {
    pub cols: usize,
    words: usize,
    rows: Vec<Vec<u64>>,
}

impl BitMatrix {
    pub fn new(cols: usize) -> Self {
        Self { cols, words: cols.div_ceil(64), rows: Vec::new() }
    }

    pub fn from_supports(cols: usize, supports: &[Vec<usize>]) -> Self {
        let mut m = Self::new(cols);
        for s in supports {
            m.push_support(s);
        }
        m
    }

    /// Appends a row; repeated indices cancel.
    pub fn push_support(&mut self, support: &[usize]) {
        let mut row = vec![0u64; self.words];
        for &c in support {
            assert!(c < self.cols, "column {c} out of range ({})", self.cols);
            row[c / 64] ^= 1 << (c % 64);
        }
        self.rows.push(row);
    }

    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    pub fn get(&self, r: usize, c: usize) -> bool {
        self.rows[r][c / 64] >> (c % 64) & 1 == 1
    }

    pub fn support(&self, r: usize) -> Vec<usize> {
        (0..self.cols).filter(|&c| self.get(r, c)).collect()
    }

    fn xor_row(&mut self, dst: usize, src: usize) {
        let s = self.rows[src].clone();
        for (d, s) in self.rows[dst].iter_mut().zip(s) {
            *d ^= s;
        }
    }

    /// Gauss-Jordan elimination visiting columns in `order`; pivot rows end up
    /// first. `rhs`, if given, is transformed alongside. Returns pivot columns.
    pub fn reduce(&mut self, order: &[usize], mut rhs: Option<&mut Vec<bool>>) -> Vec<usize> {
        let mut pivots = Vec::new();
        for &c in order {
            let top = pivots.len();
            if top == self.rows.len() {
                break;
            }
            let Some(p) = (top..self.rows.len()).find(|&r| self.get(r, c)) else { continue };
            self.rows.swap(top, p);
            if let Some(b) = rhs.as_deref_mut() {
                b.swap(top, p);
            }
            for r in 0..self.rows.len() {
                if r != top && self.get(r, c) {
                    self.xor_row(r, top);
                    if let Some(b) = rhs.as_deref_mut() {
                        b[r] ^= b[top];
                    }
                }
            }
            pivots.push(c);
        }
        pivots
    }

    pub fn rank(&self) -> usize {
        let order: Vec<usize> = (0..self.cols).collect();
        self.clone().reduce(&order, None).len()
    }

    /// Basis of `{x : M x = 0}` as supports.
    pub fn kernel(&self) -> Vec<Vec<usize>> {
        let order: Vec<usize> = (0..self.cols).collect();
        let mut m = self.clone();
        let pivots = m.reduce(&order, None);
        (0..self.cols)
            .filter(|c| !pivots.contains(c))
            .map(|free| {
                let mut v = vec![free];
                v.extend(pivots.iter().enumerate().filter(|&(r, _)| m.get(r, free)).map(|(_, &c)| c));
                v.sort_unstable();
                v
            })
            .collect()
    }

    /// Solves `M x = rhs`, preferring to put weight on columns early in `order`.
    pub fn solve(&self, rhs: &[bool], order: &[usize]) -> Option<Vec<bool>> {
        let mut m = self.clone();
        let mut b = rhs.to_vec();
        let pivots = m.reduce(order, Some(&mut b));
        if b[pivots.len()..].iter().any(|&x| x) {
            return None;
        }
        let mut x = vec![false; self.cols];
        for (r, &c) in pivots.iter().enumerate() {
            x[c] = b[r];
        }
        Some(x)
    }
}
