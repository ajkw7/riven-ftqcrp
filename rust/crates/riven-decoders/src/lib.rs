//! Interchangeable QEC decoders mapping measured syndromes to proposed
//! physical-qubit corrections (majority vote, lookup table, MWPM, union-find,
//! belief propagation with ordered statistics, tensor network, and a trained
//! neural network).

use std::collections::HashMap;

pub mod blossom;
pub mod bp;
pub mod gf2;
pub mod graph;
pub mod neural;
pub mod osd;
pub mod tensor_network;
pub use bp::{belief_propagation_decode, ParityCheckMatrix};
pub use neural::{NeuralDecoder, TrainOptions};
pub use osd::BpOsdDecoder;
pub use tensor_network::TensorNetworkDecoder;
pub use graph::{Decoder, DecodingGraph, MatchedPair, MwpmDecoder, UnionFindDecoder};

/// One error type of a CSS code as a classical decoding problem: which qubits
/// each check covers, plus the logical structure class-based decoders need.
#[derive(Debug, Clone)]
pub struct DecodingProblem {
    pub checks: ParityCheckMatrix,
    /// Supports whose parity against an error gives its logical class.
    pub logical_tests: Vec<Vec<usize>>,
    /// Undetectable errors with `logical_ops[i]` flipping only `logical_tests[i]`.
    pub logical_ops: Vec<Vec<usize>>,
}

impl DecodingProblem {
    pub fn syndrome(&self, error: &[bool]) -> Vec<bool> {
        parities(&self.checks.checks, error)
    }

    pub fn logical_class(&self, error: &[bool]) -> Vec<bool> {
        parities(&self.logical_tests, error)
    }

    fn defects_to_syndrome(&self, defects: &[usize]) -> Vec<bool> {
        let mut s = vec![false; self.checks.checks.len()];
        for &d in defects {
            s[d] ^= true;
        }
        s
    }

    /// Moves `error` into logical class `target` using the logical operators.
    fn shift_to_class(&self, error: &mut [bool], target: &[bool]) {
        let current = self.logical_class(error);
        for (i, op) in self.logical_ops.iter().enumerate() {
            if current[i] != target[i] {
                for &q in op {
                    error[q] ^= true;
                }
            }
        }
    }
}

fn parities(rows: &[Vec<usize>], error: &[bool]) -> Vec<bool> {
    rows.iter()
        .map(|r| r.iter().fold(false, |acc, &q| acc ^ error[q]))
        .collect()
}

fn support(bits: &[bool]) -> Vec<usize> {
    (0..bits.len()).filter(|&i| bits[i]).collect()
}

/// Specialized decoder for the 3-qubit bit-flip repetition code: given the
/// two adjacent-parity syndrome bits (Z0Z1, Z1Z2), returns the qubit to
/// flip, or None if no single-qubit error is consistent with the syndrome.
pub struct MajorityVoteDecoder3;

impl MajorityVoteDecoder3 {
    pub fn decode(&self, s01: bool, s12: bool) -> Option<usize> {
        match (s01, s12) {
            (false, false) => None,
            (true, false) => Some(0),
            (true, true) => Some(1),
            (false, true) => Some(2),
        }
    }
}

/// Generic syndrome -> correction lookup table, suitable for any small code
/// where the syndrome space can be enumerated by brute force.
pub struct LookupTableDecoder {
    table: HashMap<Vec<bool>, Vec<usize>>,
}

impl LookupTableDecoder {
    pub fn new(table: HashMap<Vec<bool>, Vec<usize>>) -> Self {
        Self { table }
    }

    /// Builds a table by enumerating every error pattern of weight 0..=
    /// `max_weight` among `num_qubits` physical qubits, computing its
    /// syndrome via `syndrome_fn`, and keeping the lowest-weight correction
    /// for each syndrome seen (first-seen wins on ties, which is
    /// automatically lowest weight since patterns are enumerated in
    /// increasing weight order).
    pub fn build(
        num_qubits: usize,
        max_weight: usize,
        syndrome_fn: impl Fn(&[usize]) -> Vec<bool>,
    ) -> Self {
        let mut table: HashMap<Vec<bool>, Vec<usize>> = HashMap::new();
        for weight in 0..=max_weight {
            for combo in combinations(num_qubits, weight) {
                let syndrome = syndrome_fn(&combo);
                table.entry(syndrome).or_insert(combo);
            }
        }
        Self { table }
    }

    pub fn decode(&self, syndrome: &[bool]) -> Vec<usize> {
        self.table.get(syndrome).cloned().unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

/// Every size-`k` subset of `0..n`, in lexicographic order (iterative).
fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return vec![vec![]];
    }
    if k > n {
        return vec![];
    }

    let mut result = Vec::new();
    let mut current: Vec<usize> = (0..k).collect();
    let max_iterations = 1usize << n.min((usize::BITS - 1) as usize);

    for _ in 0..max_iterations {
        result.push(current.clone());

        // Find the rightmost index that can still be advanced.
        let mut i = k;
        let mut done = true;
        while i > 0 {
            i -= 1;
            if current[i] != i + n - k {
                done = false;
                break;
            }
        }
        if done {
            break;
        }

        current[i] += 1;
        for j in (i + 1)..k {
            current[j] = current[j - 1] + 1;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn majority_vote_matches_expected_table() {
        let d = MajorityVoteDecoder3;
        assert_eq!(d.decode(false, false), None);
        assert_eq!(d.decode(true, false), Some(0));
        assert_eq!(d.decode(true, true), Some(1));
        assert_eq!(d.decode(false, true), Some(2));
    }

    #[test]
    fn lookup_table_matches_majority_vote_for_repetition_code() {
        // Syndrome function for the 3-qubit repetition code: s0 = parity(q0,q1)
        // flipped, s1 = parity(q1,q2) flipped, given which qubits have an X error.
        let syndrome_fn = |errors: &[usize]| -> Vec<bool> {
            let has = |q: usize| errors.contains(&q);
            vec![has(0) ^ has(1), has(1) ^ has(2)]
        };
        let table = LookupTableDecoder::build(3, 1, syndrome_fn);
        let mv = MajorityVoteDecoder3;

        for &(s0, s1) in &[(false, false), (true, false), (true, true), (false, true)] {
            let expected: Vec<usize> = mv.decode(s0, s1).into_iter().collect();
            assert_eq!(table.decode(&[s0, s1]), expected);
        }
    }

    #[test]
    fn combinations_are_correct() {
        assert_eq!(combinations(3, 0), vec![Vec::<usize>::new()]);
        assert_eq!(combinations(3, 1), vec![vec![0], vec![1], vec![2]]);
        assert_eq!(combinations(3, 2), vec![vec![0, 1], vec![0, 2], vec![1, 2]]);
    }
}
