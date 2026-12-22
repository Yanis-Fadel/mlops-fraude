import numpy as np
import pandas as pd
import pytest

from fraudops.config import FEATURES, TARGET
from fraudops.data import DriftScenario, OLD_SIGNATURE, reference_stats, split_reference_stream
from fraudops.model import best_threshold, evaluate, time_split, train
from fraudops.monitoring import data_drift, performance_alert, psi


def fake_data(n=6000, hours=48, seed=0, fraud_rate=0.02):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Amount"] = rng.gamma(2, 40, n)
    df[TARGET] = (rng.random(n) < fraud_rate).astype(int)
    df.loc[df[TARGET] == 1, "V14"] -= 4          # signature des fraudes
    df["Time"] = np.sort(rng.uniform(0, hours * 3600, n))
    return df


def test_psi_detects_shift_but_not_noise():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < 0.05
    assert psi(ref, rng.normal(loc=1.0, size=5000)) > 0.2


def test_split_is_chronological():
    ref, stream = split_reference_stream(fake_data())
    assert ref["Time"].max() < 24 * 3600 <= stream[0]["Time"].min()
    assert len(stream) == 24


def test_threshold_minimises_cost():
    y = np.array([0] * 95 + [1] * 5)
    p = np.r_[np.linspace(0, 0.4, 95), np.linspace(0.6, 0.9, 5)]
    t = best_threshold(y, p)
    assert 0.4 < t <= 0.6


def test_model_learns_and_evaluate_counts():
    df = fake_data(n=8000)
    tr, va = time_split(df)
    m = train(tr, va)
    r = evaluate(m, va)
    assert r["tp"] + r["fn"] == r["frauds"]
    assert r["recall"] > 0.8


def test_concept_drift_erases_old_signature_only_for_frauds():
    df = fake_data(n=8000)
    ref, stream = split_reference_stream(df)
    stats = reference_stats(ref)
    b = stream[12]
    d = DriftScenario(concept_start=0, concept_ramp=1, covariate_start=99).apply(b, 12, stats,
                                                                              np.random.default_rng(0))
    legit = b[TARGET] == 0
    pd.testing.assert_frame_equal(d[legit], b[legit])          # transactions normales intactes
    fraud = b[TARGET] == 1
    assert d.loc[fraud, OLD_SIGNATURE[0]].mean() > b.loc[fraud, OLD_SIGNATURE[0]].mean() + 2


def test_data_drift_alert_on_covariate_shift():
    df = fake_data(n=8000)
    ref, stream = split_reference_stream(df)
    stats = reference_stats(ref)
    shifted = DriftScenario(concept_start=99, covariate_start=0, shift_sigma=1.5).apply(
        stream[3], 3, stats, np.random.default_rng(0))
    assert not data_drift(ref, stream[3])["alert"]
    rep = data_drift(ref, shifted)
    assert rep["alert"] and {"V1", "V3", "V7", "Amount"} <= set(rep["drifted"])


@pytest.mark.parametrize("tp,fn,alert", [(9, 1, False), (5, 6, True), (2, 2, False)])
def test_performance_alert(tp, fn, alert):
    _, a = performance_alert([{"tp": tp, "fn": fn}])
    assert a is alert
