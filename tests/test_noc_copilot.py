from noc_copilot import NocCopilot, make_incidents, evaluate, RUNBOOKS

copilot = NocCopilot()


def test_corpus_size():
    assert len(RUNBOOKS) >= 20


def test_power_incident_triaged_as_power():
    rec = copilot.recommend("rectifier mains failure battery discharging low voltage")
    assert rec["root_cause"] == "power"
    assert rec["runbooks"][0]["actions"]


def test_fibre_incident_triaged_as_transmission():
    rec = copilot.recommend("fibre cut OTDR optical loss ring break")
    assert rec["root_cause"] == "transmission"


def test_evaluation_quality():
    m = evaluate(copilot, make_incidents(300, seed=1))
    assert m["top1_accuracy"] > 0.7
    assert m["top3_accuracy"] >= m["top1_accuracy"]
    assert 0 < m["mrr"] <= 1
