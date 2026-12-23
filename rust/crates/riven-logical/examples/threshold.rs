//! Logical failure rate of a phenomenological-noise memory (p = q, one basis):
//! `cargo run --release -p riven-logical --example threshold`.
use riven_logical::spacetime::{failure_rate, memory};

fn main() {
    println!("{:>6} {:>8} {:>8} {:>8}", "p", "d=3", "d=5", "d=7");
    for p in [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04] {
        let r = [3, 5, 7].map(|d| failure_rate(&memory(d, d, p, p)[..1], 60_000, 1));
        println!("{p:>6} {:>8.5} {:>8.5} {:>8.5}", r[0], r[1], r[2]);
    }
}
