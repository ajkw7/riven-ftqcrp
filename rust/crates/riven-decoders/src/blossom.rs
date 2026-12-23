//! Exact minimum-cost perfect matching on a complete graph (Edmonds' blossom
//! algorithm, primal-dual form, O(n^3)). Vertices are 1-based inside, 0 = none;
//! indices above `n` are contracted odd cycles ("blossoms").

use std::collections::VecDeque;

#[derive(Clone, Copy, Default)]
struct Edge {
    u: usize,
    v: usize,
    w: i64,
}

struct Solver {
    n: usize,
    /// Highest index in use, blossoms included.
    top: usize,
    g: Vec<Vec<Edge>>,
    label: Vec<i64>,
    mate: Vec<usize>,
    slack: Vec<usize>,
    /// Outermost blossom containing each vertex.
    root: Vec<usize>,
    parent: Vec<usize>,
    /// `from[b][x]`: member of blossom `b` that contains vertex `x`.
    from: Vec<Vec<usize>>,
    members: Vec<Vec<usize>>,
    /// -1 free, 0 even (outer), 1 odd (inner).
    side: Vec<i8>,
    seen: Vec<usize>,
    stamp: usize,
    queue: VecDeque<usize>,
}

impl Solver {
    fn new(weight: &[Vec<i64>]) -> Self {
        let n = weight.len();
        let size = 2 * n + 2;
        let mut g = vec![vec![Edge::default(); size]; size];
        for (u, row) in g.iter_mut().enumerate() {
            for (v, e) in row.iter_mut().enumerate() {
                let w = if u != v && (1..=n).contains(&u) && (1..=n).contains(&v) { weight[u - 1][v - 1] } else { 0 };
                *e = Edge { u, v, w };
            }
        }
        let max = weight.iter().flatten().copied().max().unwrap_or(0);
        let mut from = vec![vec![0; n + 1]; size];
        for (u, row) in from.iter_mut().enumerate().take(n + 1) {
            row[u] = u;
        }
        Self {
            n,
            top: n,
            g,
            label: (0..size).map(|u| if (1..=n).contains(&u) { max } else { 0 }).collect(),
            mate: vec![0; size],
            slack: vec![0; size],
            root: (0..size).map(|u| if u <= n { u } else { 0 }).collect(),
            parent: vec![0; size],
            from,
            members: vec![Vec::new(); size],
            side: vec![-1; size],
            seen: vec![0; size],
            stamp: 0,
            queue: VecDeque::new(),
        }
    }

    fn reduced(&self, e: Edge) -> i64 {
        self.label[e.u] + self.label[e.v] - 2 * self.g[e.u][e.v].w
    }

    fn update_slack(&mut self, u: usize, x: usize) {
        if self.slack[x] == 0 || self.reduced(self.g[u][x]) < self.reduced(self.g[self.slack[x]][x]) {
            self.slack[x] = u;
        }
    }

    fn set_slack(&mut self, x: usize) {
        self.slack[x] = 0;
        for u in 1..=self.n {
            if self.g[u][x].w > 0 && self.root[u] != x && self.side[self.root[u]] == 0 {
                self.update_slack(u, x);
            }
        }
    }

    fn push(&mut self, x: usize) {
        if x <= self.n {
            self.queue.push_back(x);
        } else {
            for m in self.members[x].clone() {
                self.push(m);
            }
        }
    }

    fn set_root(&mut self, x: usize, b: usize) {
        self.root[x] = b;
        if x > self.n {
            for m in self.members[x].clone() {
                self.set_root(m, b);
            }
        }
    }

    /// Even-length position of member `x` along the blossom's cycle.
    fn position(&mut self, b: usize, x: usize) -> usize {
        let at = self.members[b].iter().position(|&m| m == x).expect("member of the blossom");
        if at % 2 == 1 {
            self.members[b][1..].reverse();
            self.members[b].len() - at
        } else {
            at
        }
    }

    fn set_mate(&mut self, u: usize, v: usize) {
        let e = self.g[u][v];
        self.mate[u] = e.v;
        if u > self.n {
            let x = self.from[u][e.u];
            let at = self.position(u, x);
            for i in 0..at {
                let (a, b) = (self.members[u][i], self.members[u][i ^ 1]);
                self.set_mate(a, b);
            }
            self.set_mate(x, v);
            self.members[u].rotate_left(at);
        }
    }

    fn augment(&mut self, mut u: usize, mut v: usize) {
        loop {
            let next = self.root[self.mate[u]];
            self.set_mate(u, v);
            if next == 0 {
                return;
            }
            let up = self.root[self.parent[next]];
            self.set_mate(next, up);
            (u, v) = (up, next);
        }
    }

    fn common_ancestor(&mut self, mut u: usize, mut v: usize) -> usize {
        self.stamp += 1;
        while u != 0 || v != 0 {
            if u != 0 {
                if self.seen[u] == self.stamp {
                    return u;
                }
                self.seen[u] = self.stamp;
                u = self.root[self.mate[u]];
                if u != 0 {
                    u = self.root[self.parent[u]];
                }
            }
            std::mem::swap(&mut u, &mut v);
        }
        0
    }

    fn contract(&mut self, u: usize, ancestor: usize, v: usize) {
        let b = (self.n + 1..=self.top).find(|&b| self.root[b] == 0).unwrap_or(self.top + 1);
        self.top = self.top.max(b);
        self.label[b] = 0;
        self.side[b] = 0;
        self.mate[b] = self.mate[ancestor];
        let mut cycle = vec![ancestor];
        for (turn, start) in [u, v].into_iter().enumerate() {
            let mut x = start;
            while x != ancestor {
                let y = self.root[self.mate[x]];
                cycle.extend([x, y]);
                self.push(y);
                x = self.root[self.parent[y]];
            }
            if turn == 0 {
                cycle[1..].reverse();
            }
        }
        self.members[b] = cycle.clone();
        self.set_root(b, b);
        for x in 1..=self.top {
            self.g[b][x].w = 0;
            self.g[x][b].w = 0;
        }
        self.from[b].fill(0);
        for m in cycle {
            for x in 1..=self.top {
                if self.g[b][x].w == 0 || self.reduced(self.g[m][x]) < self.reduced(self.g[b][x]) {
                    self.g[b][x] = self.g[m][x];
                    self.g[x][b] = self.g[x][m];
                }
            }
            for x in 1..=self.n {
                if self.from[m][x] != 0 {
                    self.from[b][x] = m;
                }
            }
        }
        self.set_slack(b);
    }

    fn expand(&mut self, b: usize) {
        for m in self.members[b].clone() {
            self.set_root(m, m);
        }
        let entry = self.from[b][self.g[b][self.parent[b]].u];
        let at = self.position(b, entry);
        let cycle = self.members[b].clone();
        for i in (0..at).step_by(2) {
            let (inner, outer) = (cycle[i], cycle[i + 1]);
            self.parent[inner] = self.g[outer][inner].u;
            self.side[inner] = 1;
            self.side[outer] = 0;
            self.slack[inner] = 0;
            self.set_slack(outer);
            self.push(outer);
        }
        self.side[entry] = 1;
        self.parent[entry] = self.parent[b];
        for &m in &cycle[at + 1..] {
            self.side[m] = -1;
            self.set_slack(m);
        }
        self.root[b] = 0;
    }

    /// Handles a tight edge; true once it completes an augmenting path.
    fn tight(&mut self, e: Edge) -> bool {
        let (u, v) = (self.root[e.u], self.root[e.v]);
        if self.side[v] == -1 {
            self.parent[v] = e.u;
            self.side[v] = 1;
            let next = self.root[self.mate[v]];
            self.slack[v] = 0;
            self.slack[next] = 0;
            self.side[next] = 0;
            self.push(next);
        } else if self.side[v] == 0 {
            let ancestor = self.common_ancestor(u, v);
            if ancestor == 0 {
                self.augment(u, v);
                self.augment(v, u);
                return true;
            }
            self.contract(u, ancestor, v);
        }
        false
    }

    /// Adds one pair to the matching; false when none is left to add.
    fn grow(&mut self) -> bool {
        self.side.fill(-1);
        self.slack.fill(0);
        self.queue.clear();
        for x in 1..=self.top {
            if self.root[x] == x && self.mate[x] == 0 {
                self.parent[x] = 0;
                self.side[x] = 0;
                self.push(x);
            }
        }
        if self.queue.is_empty() {
            return false;
        }
        loop {
            while let Some(u) = self.queue.pop_front() {
                if self.side[self.root[u]] == 1 {
                    continue;
                }
                for v in 1..=self.n {
                    if self.g[u][v].w > 0 && self.root[u] != self.root[v] {
                        if self.reduced(self.g[u][v]) == 0 {
                            if self.tight(self.g[u][v]) {
                                return true;
                            }
                        } else {
                            self.update_slack(u, self.root[v]);
                        }
                    }
                }
            }
            let mut d = i64::MAX;
            for b in self.n + 1..=self.top {
                if self.root[b] == b && self.side[b] == 1 {
                    d = d.min(self.label[b] / 2);
                }
            }
            for x in 1..=self.top {
                if self.root[x] == x && self.slack[x] != 0 {
                    let r = self.reduced(self.g[self.slack[x]][x]);
                    match self.side[x] {
                        -1 => d = d.min(r),
                        0 => d = d.min(r / 2),
                        _ => {}
                    }
                }
            }
            for u in 1..=self.n {
                match self.side[self.root[u]] {
                    0 if self.label[u] <= d => return false,
                    0 => self.label[u] -= d,
                    1 => self.label[u] += d,
                    _ => {}
                }
            }
            for b in self.n + 1..=self.top {
                if self.root[b] == b {
                    match self.side[b] {
                        0 => self.label[b] += 2 * d,
                        1 => self.label[b] -= 2 * d,
                        _ => {}
                    }
                }
            }
            self.queue.clear();
            for x in 1..=self.top {
                let s = self.slack[x];
                if self.root[x] == x && s != 0 && self.root[s] != x && self.reduced(self.g[s][x]) == 0 && self.tight(self.g[s][x]) {
                    return true;
                }
            }
            for b in self.n + 1..=self.top {
                if self.root[b] == b && self.side[b] == 1 && self.label[b] == 0 {
                    self.expand(b);
                }
            }
        }
    }
}

/// Minimum-cost perfect matching for a symmetric cost matrix of even size.
/// Returns each vertex's partner.
pub fn min_cost_perfect_matching(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    assert!(n % 2 == 0, "a perfect matching needs an even number of vertices");
    // Integer weights keep the tightness tests exact; the offset makes every
    // perfect matching outweigh every imperfect one.
    let scale = 1e6;
    let max = cost.iter().flatten().copied().filter(|c| c.is_finite()).fold(0.0, f64::max);
    let top = (max * scale) as i64 + 1;
    let offset = top * (n as i64 + 1);
    let weight: Vec<Vec<i64>> = cost.iter().map(|r| r.iter().map(|&c| offset - (c.min(max) * scale).round() as i64).collect()).collect();
    let mut s = Solver::new(&weight);
    while s.grow() {}
    (1..=n).map(|u| s.mate[u] - 1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn matches_dynamic_programming() {
        let mut rng = StdRng::seed_from_u64(9);
        for trial in 0..3000 {
            let n = 2 * rng.gen_range(1..=7);
            let mut cost = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..i {
                    // Few distinct values half the time, to force ties and nested blossoms.
                    let c = if trial % 2 == 0 { f64::from(rng.gen_range(0..4)) } else { rng.gen_range(0.0..10.0) };
                    cost[i][j] = c;
                    cost[j][i] = c;
                }
            }
            let mut best = vec![f64::INFINITY; 1 << n];
            best[0] = 0.0;
            for set in 1usize..1 << n {
                let i = set.trailing_zeros() as usize;
                for j in (i + 1..n).filter(|j| set >> j & 1 == 1) {
                    best[set] = best[set].min(cost[i][j] + best[set & !(1 << i) & !(1 << j)]);
                }
            }
            let mate = min_cost_perfect_matching(&cost);
            assert!((0..n).all(|i| mate[i] != i && mate[mate[i]] == i));
            let total: f64 = (0..n).map(|i| cost[i][mate[i]]).sum::<f64>() / 2.0;
            assert!((total - best[(1 << n) - 1]).abs() < 1e-4, "{total} vs {}", best[(1 << n) - 1]);
        }
    }
}
