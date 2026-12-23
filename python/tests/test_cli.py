import csv
import io

from riven import cli


def test_sweep_prints_intervals_and_says_when_union_find_ran(capsys):
    args = ["sweep", "--code", "surface", "--rates", "0,0.05", "--trials", "100", "--rounds", "2"]
    assert cli.main([*args, "--decoder", "belief_propagation"]) == 0
    out, err = capsys.readouterr()
    quiet, noisy = csv.DictReader(io.StringIO(out))
    assert quiet["logical_failures"] == "0" and float(quiet["ci_low"]) == 0.0 < float(quiet["ci_high"]) < 0.05
    assert float(noisy["ci_low"]) < float(noisy["logical_error_rate"]) < float(noisy["ci_high"])
    assert noisy["union_find_trials"] == "100" and "UnionFind" in noisy["code"]
    assert "in 200 of 200 belief_propagation trials" in err

    assert cli.main([*args, "--decoder", "union_find"]) == 0
    assert capsys.readouterr().err == ""
