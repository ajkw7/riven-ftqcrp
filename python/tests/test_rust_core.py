import pytest

from riven import riven_rust as rr


def test_stabilizer_tableau_bell_pair_correlated():
    outcomes = []
    for seed in range(30):
        t = rr.StabilizerTableau(2, seed)
        t.h(0)
        t.cnot(0, 1)
        m0 = t.measure(0)
        m1 = t.measure(1)
        outcomes.append((m0, m1))
    assert all(m0 == m1 for m0, m1 in outcomes)


def test_stabilizer_tableau_identity_stabilizers():
    t = rr.StabilizerTableau(2, 0)
    assert t.stabilizers() == ["+ZI", "+IZ"]


def test_stabilizer_tableau_bell_stabilizers():
    t = rr.StabilizerTableau(2, 0)
    t.h(0)
    t.cnot(0, 1)
    assert set(t.stabilizers()) == {"+XX", "+ZZ"}


def test_bit_flip_trial_no_noise_never_fails():
    for seed in range(50):
        r = rr.run_bit_flip_trial(0.0, seed)
        assert r.logical_error is False
        assert r.syndrome == (False, False)
        assert r.correction is None


def test_bit_flip_trial_matches_analytic_rate():
    p = 0.15
    trials = 20_000
    failures = 0
    for seed in range(trials):
        if rr.run_bit_flip_trial(p, seed).logical_error:
            failures += 1
    empirical = failures / trials
    analytic = rr.analytic_logical_error_rate(p)
    assert empirical == pytest.approx(analytic, abs=0.01)


def test_threshold_sweep_is_deterministic_given_seed():
    ps = [0.05, 0.1, 0.2]
    a = rr.run_bit_flip_threshold_sweep(ps, 2000, 7)
    b = rr.run_bit_flip_threshold_sweep(ps, 2000, 7)
    assert [p.logical_failures for p in a] == [p.logical_failures for p in b]


def test_threshold_sweep_matches_analytic_curve():
    ps = [0.02, 0.1, 0.3]
    points = rr.run_bit_flip_threshold_sweep(ps, 20_000, 99)
    for pt in points:
        assert pt.logical_error_rate == pytest.approx(pt.analytic_logical_error_rate, abs=0.01)


def test_surface_trial_matched_pairs_only_reference_fired_ancillas():
    lattice = rr.SurfaceCodeLattice(3)
    all_ancillas = {c[1] for c in lattice.checks()}
    for seed in range(20):
        r = lattice.run_trial(0.1, seed, "mwpm")
        fired = set(r.x_defect_history[0]) | set(r.z_defect_history[0])
        for a, b in r.x_matched_pairs + r.z_matched_pairs:
            assert a in fired and a in all_ancillas
            if b is not None:
                assert b in fired and b in all_ancillas


def test_surface_multiround_trial_matched_pairs_reference_final_round():
    lattice = rr.SurfaceCodeLattice(3)
    r = lattice.run_multiround_trial(0.05, 5, 4, "union_find")
    fired = set(r.x_defect_history[-1]) | set(r.z_defect_history[-1])
    for a, b in r.x_matched_pairs + r.z_matched_pairs:
        assert a in fired
        if b is not None:
            assert b in fired
