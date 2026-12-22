"""Demo: triage sample incidents + evaluate on synthetic labelled set."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from noc_copilot import NocCopilot, make_incidents, evaluate

ROOT = os.path.join(os.path.dirname(__file__), "..")
copilot = NocCopilot()
samples = [
    "Rectifier alarm at Dhaka-114, mains failed and battery discharging, autonomy low",
    "Microwave link RSL dropped sharply after rain, hop fading towards Sylhet-118",
    "Shelter temperature high, aircon failed, equipment overheating at Khulna-031",
]
for s in samples:
    rec = copilot.recommend(s)
    print(f"\nINCIDENT: {s}")
    print(f"  root cause: {rec['root_cause']} (confidence {rec['confidence']:.2f})")
    for h in rec["runbooks"]:
        print(f"  [{h['score']:.2f}] {h['title']} -> {h['actions'][0]}")

metrics = evaluate(copilot, make_incidents(600))
print(f"\nEvaluation on {metrics['n_incidents']} synthetic incidents: "
      f"top-1 {metrics['top1_accuracy']:.3f}, top-3 {metrics['top3_accuracy']:.3f}, "
      f"MRR {metrics['mrr']:.3f}")
for c, a in metrics["per_category_top1"].items():
    print(f"  {c:16s} top-1 {a:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
axes[0].bar(["top-1", "top-3", "MRR"],
            [metrics["top1_accuracy"], metrics["top3_accuracy"], metrics["mrr"]],
            color=["#0B6E4F", "#2471A3", "#6C3483"])
axes[0].set_ylim(0, 1.05); axes[0].set_title("Retrieval quality (synthetic incidents)")
cats = list(metrics["per_category_top1"])
axes[1].barh(cats, [metrics["per_category_top1"][c] for c in cats],
             color="#B7950B")
axes[1].set_xlim(0, 1.05); axes[1].set_title("Top-1 accuracy by category")
fig.suptitle("AI NOC copilot — offline runbook retrieval", fontweight="bold")
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "results", "results.png"), dpi=150)
with open(os.path.join(ROOT, "results", "metrics.json"), "w") as f:
    json.dump({"data": "synthetic labelled incidents; illustrative runbooks",
               **metrics}, f, indent=2)
print("\nWrote results/metrics.json and results/results.png")
