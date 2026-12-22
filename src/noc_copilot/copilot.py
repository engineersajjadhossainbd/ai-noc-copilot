"""Offline incident runbook retrieval + root-cause recommendation.

A NOC engineer pastes an alarm/incident description; the copilot returns
the most relevant runbooks, a root-cause category vote, a confidence
score and the first recommended actions. It runs fully offline (TF-IDF
over a curated runbook corpus -- no external LLM API, no data leaving
the operations centre), which matters for operators with strict data
policies and for sites with poor connectivity during major incidents.

Evaluation uses SYNTHETIC incident reports generated from paraphrase
templates with typos, abbreviations and distractor details, so retrieval
quality (top-k accuracy, MRR) is measured, not asserted. The runbook
corpus itself is illustrative, written from generic telecom practice.
"""
from __future__ import annotations

import random
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# category -> (title, keywords/symptoms, first actions)
RUNBOOKS = [
    ("power", "Site power failure / rectifier alarm",
     "rectifier mains failure battery discharge low voltage DC power outage generator fuel",
     ["Check mains + generator status", "Verify battery autonomy remaining",
      "Dispatch power team if autonomy < 2h"]),
    ("power", "Battery string degradation",
     "battery health capacity test cell voltage imbalance backup time reduced",
     ["Run capacity test", "Inspect cell voltages", "Schedule string replacement"]),
    ("transmission", "Microwave link degradation",
     "microwave link fade RSL drop rain fade alignment LOS interference hop",
     ["Check RSL trend vs rain", "Verify alignment", "Inspect for new obstruction"]),
    ("transmission", "Fibre cut / optical loss",
     "fibre cut OTDR optical power loss splice attenuation backbone ring break",
     ["Run OTDR trace", "Locate break distance", "Dispatch fibre crew"]),
    ("radio", "High VSWR / antenna fault",
     "VSWR alarm antenna feeder return loss sector degraded RET tilt",
     ["Check VSWR per sector", "Inspect feeder connectors", "Verify RET calibration"]),
    ("radio", "Interference / poor SINR",
     "interference SINR uplink noise floor external interferer throughput drop sector",
     ["Check noise floor trend", "Identify interferer band", "Coordinate spectrum scan"]),
    ("radio", "Cell sleeping / no traffic",
     "sleeping cell zero traffic RRC attempts drop users cannot attach sector silent",
     ["Check cell state + alarms", "Restart cell", "Verify neighbour relations"]),
    ("core", "S1/NG interface failure",
     "S1 NG interface MME AMF association SCTP eNodeB gNodeB disconnected core",
     ["Check SCTP association", "Verify IP reachability to core", "Escalate to core team"]),
    ("core", "High attach failure rate",
     "attach failure authentication HSS HLR rejection subscribers cannot register",
     ["Check HSS load/errors", "Verify PLMN config", "Escalate to core team"]),
    ("transport_ip", "IP backhaul congestion",
     "backhaul congestion packet loss latency jitter QoS queue drops transport",
     ["Check link utilisation", "Verify QoS queues", "Reroute / upgrade capacity"]),
    ("transport_ip", "Router / switch hardware fault",
     "router switch line card reboot crash hardware failure chassis alarm",
     ["Check chassis alarms", "Fail over to standby", "Raise hardware RMA"]),
    ("environment", "High temperature / cooling failure",
     "temperature alarm aircon cooling failure shelter hot HVAC compressor",
     ["Check AC status", "Verify door/seal", "Dispatch facilities team"]),
    ("environment", "Flooding / water ingress",
     "flood water ingress shelter monsoon drainage site access submerged",
     ["Assess safety first", "Isolate power if submerged", "Deploy portable generator"]),
    ("security", "Site intrusion / theft",
     "intrusion door alarm theft copper battery stolen vandalism security",
     ["Notify security", "Check camera/door log", "Inventory missing equipment"]),
    ("software", "Software upgrade failure / rollback",
     "software upgrade failed rollback version mismatch node restart loop load error",
     ["Halt upgrade campaign", "Rollback node", "Collect logs for vendor"]),
    ("software", "Licence / capacity feature expiry",
     "licence expired feature capacity users limit throughput capped feature key",
     ["Check licence status", "Apply emergency licence", "Renew feature key"]),
    ("synchronisation", "Clock synchronisation loss",
     "GPS sync clock drift PTP NTP holdover timing alarm phase error TDD",
     ["Check GPS antenna/feed", "Verify PTP grandmaster", "Monitor holdover drift"]),
    ("capacity", "Congestion / PRB saturation",
     "PRB utilisation congestion busy hour capacity users throughput complaints hotspot",
     ["Check busy-hour PRB", "Load-balance neighbours", "Plan capacity expansion"]),
    ("capacity", "Mass event traffic surge",
     "stadium concert festival mass event traffic surge temporary capacity COW",
     ["Deploy COW / small cell", "Tune admission control", "Monitor KPIs live"]),
    ("power", "Generator fail to start",
     "generator fail start ATS transfer fuel starter battery cranking diesel",
     ["Check starter battery + fuel", "Manual start attempt", "Dispatch generator crew"]),
    ("transmission", "E1/TDM clock slips",
     "E1 slips TDM legacy BSC link errors frame alignment transmission legacy",
     ["Check clock source", "Inspect E1 cabling", "Migrate to IP if planned"]),
    ("radio", "Handover failure spike",
     "handover failure mobility X2 Xn neighbour drop call moving users boundary",
     ["Check neighbour list", "Verify X2/Xn links", "Tune handover offsets"]),
    ("core", "DNS / APN resolution failure",
     "APN DNS data session PDP PDU context internet not working subscribers data",
     ["Check APN config", "Verify DNS servers", "Test data session end-to-end"]),
    ("environment", "Lightning / surge damage",
     "lightning surge arrester burnt equipment storm damage earthing",
     ["Inspect surge protection", "Check earthing resistance", "Replace damaged units"]),
]

# Paraphrase templates per category for synthetic evaluation incidents.
TEMPLATES = {
    "power": ["{site} rectifier alarm, mains fail, battery discharging fast",
              "DC low voltage at {site}, generator not supporting load",
              "power outage reported {site}, backup running out"],
    "transmission": ["microwave hop to {site} RSL dropped 15 dB, link fading",
                     "fibre ring break suspected near {site}, optical loss high",
                     "transmission link down {site}, OTDR needed"],
    "radio": ["VSWR high on sector 2 at {site}, antenna fault suspected",
              "users complain poor SINR and slow data around {site}",
              "cell at {site} sleeping, zero traffic since morning"],
    "core": ["eNodeB {site} S1 disconnected from MME",
             "attach failures spiking, subscribers cannot register {site}",
             "AMF association down for gNodeB {site}"],
    "transport_ip": ["backhaul packet loss and latency high towards {site}",
                     "aggregation router line card rebooting near {site}",
                     "IP transport congestion, QoS drops at {site}"],
    "environment": ["shelter temperature alarm {site}, aircon not cooling",
                    "flood water entering site {site}, access road submerged",
                    "lightning damage suspected at {site}, arrester burnt"],
    "security": ["door intrusion alarm {site}, battery theft reported",
                 "copper cable stolen from {site}, vandalism"],
    "software": ["software upgrade failed at {site}, node in restart loop",
                 "licence expired, capacity feature capped at {site}"],
    "synchronisation": ["GPS sync lost at {site}, clock in holdover",
                        "PTP timing alarm, phase drift at {site}"],
    "capacity": ["PRB saturation busy hour {site}, congestion complaints",
                 "mass event near {site}, traffic surge overwhelming cells"],
}
SITES = ["Dhaka-114", "Chattogram-207", "Khulna-031", "Sylhet-118",
         "Barishal-052", "Rajshahi-077", "Cumilla-140", "Rangpur-063"]
DISTRACTORS = ["customer called twice", "ticket raised by field team",
               "started after rain", "VIP area nearby", "second time this week"]


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", text.lower())


class NocCopilot:
    """TF-IDF retrieval over runbooks + category voting."""

    def __init__(self, runbooks=RUNBOOKS):
        self.runbooks = runbooks
        corpus = [_normalise(f"{t} {k}") for _, t, k, _ in runbooks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(corpus)

    def recommend(self, incident: str, top_k: int = 3) -> dict:
        q = self.vectorizer.transform([_normalise(incident)])
        sims = cosine_similarity(q, self.matrix)[0]
        order = np.argsort(-sims)[:top_k]
        hits = [{"category": self.runbooks[i][0], "title": self.runbooks[i][1],
                 "score": round(float(sims[i]), 3),
                 "actions": self.runbooks[i][3]} for i in order]
        # Root-cause vote: sum similarity by category over all runbooks.
        votes: dict[str, float] = {}
        for i, s in enumerate(sims):
            votes[self.runbooks[i][0]] = votes.get(self.runbooks[i][0], 0) + float(s)
        ranked = sorted(votes.items(), key=lambda kv: -kv[1])
        total = sum(v for _, v in ranked) or 1.0
        return {"incident": incident, "runbooks": hits,
                "root_cause": ranked[0][0],
                "confidence": round(ranked[0][1] / total, 3),
                "category_ranking": [(c, round(v / total, 3)) for c, v in ranked[:3]]}


def make_incidents(n: int = 600, seed: int = 42):
    """Synthetic labelled incidents with noise + distractors."""
    rng = random.Random(seed)
    cats = list(TEMPLATES)
    out = []
    for _ in range(n):
        cat = rng.choice(cats)
        text = rng.choice(TEMPLATES[cat]).format(site=rng.choice(SITES))
        if rng.random() < 0.5:
            text += ", " + rng.choice(DISTRACTORS)
        if rng.random() < 0.25:  # typo noise: drop a random letter
            i = rng.randrange(len(text))
            text = text[:i] + text[i + 1:]
        # Word dropout: terse alarm text often omits key terms.
        words = [w for w in text.split() if rng.random() > 0.22]
        text = " ".join(words) if words else text
        if rng.random() < 0.18:  # cross-team distractor mention
            text += ", " + rng.choice(
                ["power team informed", "transmission team copied",
                 "radio team aware", "core team notified"])
        out.append((text, cat))
    return out


def evaluate(copilot: NocCopilot, incidents) -> dict:
    top1 = top3 = 0
    rr = 0.0
    per_cat: dict[str, list[int]] = {}
    for text, cat in incidents:
        rec = copilot.recommend(text, top_k=5)
        ranking = [c for c, _ in rec["category_ranking"]]
        # full ranking for MRR beyond top-3 display
        hits_cat = [h["category"] for h in rec["runbooks"]]
        if rec["root_cause"] == cat:
            top1 += 1
        if cat in ranking:
            top3 += 1
            rr += 1.0 / (ranking.index(cat) + 1)
        per_cat.setdefault(cat, [0, 0])
        per_cat[cat][1] += 1
        per_cat[cat][0] += int(rec["root_cause"] == cat)
    n = len(incidents)
    return {"n_incidents": n, "top1_accuracy": round(top1 / n, 4),
            "top3_accuracy": round(top3 / n, 4), "mrr": round(rr / n, 4),
            "per_category_top1": {c: round(a / b, 3)
                                  for c, (a, b) in sorted(per_cat.items())}}
