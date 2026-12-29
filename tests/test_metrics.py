from fgst.metrics import exact_mcnemar_p, paired_bootstrap_ci, paired_metrics


def test_paired_transition_identity_and_denominators():
    rows = [
        {"base_success": False, "adapted_success": True, "base_parseable": True, "adapted_parseable": True, "transition": "rescue"},
        {"base_success": True, "adapted_success": False, "base_parseable": True, "adapted_parseable": True, "transition": "harm"},
        {"base_success": True, "adapted_success": True, "base_parseable": True, "adapted_parseable": True, "transition": "success_preserved"},
        {"base_success": False, "adapted_success": False, "base_parseable": False, "adapted_parseable": True, "transition": "failure_persisted"},
    ]
    result = paired_metrics(rows, n_boot=200)
    assert result["rescue"] == result["harm"] == 1
    assert result["net_gain"] == 0
    assert result["net_gain_pp"] == 0.0
    assert result["conditional_rescue"] == result["conditional_harm"] == 0.5
    assert result["base_parseable"] == 3
    assert result["adapted_parseability"] == 1.0
    assert result["parseability_delta_pp"] == 25.0
    assert result["accuracy_mcnemar_p"] == 1.0
    assert len(result["accuracy_delta_ci95_pp"]) == 2
    assert len(result["parseability_delta_ci95_pp"]) == 2


def test_exact_mcnemar_p_known_values():
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(10, 10) == 1.0
    # 10 rescues, 0 harms -> 2 * (1/2)^10 = 1/512
    assert abs(exact_mcnemar_p(10, 0) - (2.0 / 1024.0)) < 1e-12


def test_paired_bootstrap_ci_bounds():
    base = [False] * 40 + [True] * 10
    adapted = [True] * 45 + [False] * 5
    lo, hi = paired_bootstrap_ci(base, adapted, n_boot=500, seed=42)
    assert lo < 70.0 < hi
