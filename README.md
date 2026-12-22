# 🤖 AI NOC Copilot — Offline Incident Triage

**Paste an alarm, get the right runbook, a root-cause call, and first actions — fully offline, no external LLM API.** TF-IDF retrieval over a 24-runbook telecom corpus with category voting and confidence, evaluated on 600 synthetic labelled incidents.

> ⚠️ **Honesty note:** the runbook corpus is **illustrative** (written from generic telecom practice) and evaluation incidents are **synthetic** paraphrases with typos, word dropout and distractor mentions. Scores measure retrieval quality on that benchmark, not field performance.

![Results](results/results.png)

## Motivation
During major incidents, NOC engineers triage under time pressure, often with degraded connectivity and strict data policies that forbid sending network details to external AI services. An offline copilot that instantly surfaces the right runbook — and says how confident it is — is deployable where cloud LLMs are not. This draws directly on my SOC/TOC operations experience (20,000+ monthly incidents, 95% SLA).

## Research questions
1. How well does classical TF-IDF retrieval triage terse, noisy alarm text?
2. Which incident categories are confusable, and why?
3. When should the copilot abstain instead of guessing?

## Method / architecture
```
incident text → normalise → TF-IDF (1–2 grams, sublinear) cosine retrieval
             → top-k runbooks + first actions
             → root-cause vote (similarity summed by category) + confidence
```
24 runbooks across 10 categories (power, transmission, radio, core, transport/IP, environment, security, software, synchronisation, capacity). Zero network calls; runs on a laptop in the NOC.

## Results (real run, `results/metrics.json`)
| Metric (600 synthetic incidents) | Value |
|---|---|
| Top-1 root-cause accuracy | **0.985** |
| Top-3 accuracy | **0.998** |
| MRR | **0.992** |
| Weakest categories | radio 0.935, transport/IP 0.955 |

Sample triage: *"Rectifier alarm, mains failed, battery discharging"* → **power** (confidence 0.65) → "Check mains + generator status". Radio incidents are hardest — VSWR, interference and sleeping-cell symptoms share vocabulary with capacity and transmission complaints.

## Quickstart
```bash
pip install -r requirements.txt
python examples/run_demo.py     # writes results/metrics.json + results.png
python -m pytest tests -q       # 4 tests
```

## Limitations
- Synthetic benchmark: real alarm text is messier, multilingual (Bangla/English mix), and category boundaries blur.
- TF-IDF has no semantic understanding — synonyms not in the corpus are invisible.
- Confidence is a vote share, not a calibrated probability; abstention thresholds need field data.
- Runbooks are illustrative; production use needs operator-approved procedures.

## Future work
- Sentence-embedding retrieval (offline, small models) vs TF-IDF comparison
- Bangla/Banglish incident text and code-switching robustness
- Calibrated confidence + abstention; human-in-the-loop feedback learning from resolved tickets
- Integration sketch: alarm-stream ingestion, ticket auto-tagging, SLA-risk prediction

## Citation
```bibtex
@misc{shawon2026noc,
  author = {Sajjad Hossain Shawon},
  title  = {AI NOC Copilot: Offline Incident Runbook Retrieval and Root-Cause Recommendation},
  year   = {2026},
  url    = {https://github.com/engineersajjadhossainbd/ai-noc-copilot}
}
```
**Author:** Sajjad Hossain Shawon — Telecom Engineer & Smart Energy Researcher · [Portfolio](https://sajjad-shawon.vercel.app) · [ORCID](https://orcid.org/0009-0009-0497-5335)
**License:** MIT
