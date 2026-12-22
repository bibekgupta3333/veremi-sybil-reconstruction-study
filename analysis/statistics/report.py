"""Render sensitivity analyses from local aggregates only."""
import base64
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def append_sensitivity(doc):
    """Attach exact estimates, uncertainty, and embedded CSV files."""
    doc.lines.extend(["", "# Paired uncertainty and transfer checks", "",
        "Intervals are pointwise 95% percentiles over 1,000 resamples of physical sender keys within their period identity "
        "(period plus vehicle, seed 20261205). Each draw samples from the full set of keys in the comparison, "
        "keeps every observation of a sampled key and uses identical draws across models and seeds. "
        "We average AUROC across fixed seeds before taking percentiles. These intervals condition on fitted models, "
        "traffic and reference banks. They do not measure training variability. SD is the sample SD across seeds. "
        "No multiplicity adjustment was applied.", "",
        "Each cap uses the same 401,986 benign training links and 71,354 test links "
        "(48,188 benign and 23,166 GridSybil). Each link contributes one prefix. "
        "The 525 benign and 172 attacking senders contribute in proportion to link counts. "
        "Clean T32 fits use 502,773 benign training windows. Mixed and supervised fits add the same 229,080 GridSybil windows. "
        "Each T32 model sees the same 60,142 benign and 28,087 attack windows at evaluation."])
    control = pd.read_csv(HERE / "controls.csv")
    for prefix, title in [(True, "First prefixes"), (False, "Common T32 population")]:
        subset = control[control.name.str.startswith("prefix") == prefix]
        estimates = []
        for v in subset.itertuples():
            name = v.name.replace("common_", "").replace("prefix", "T").replace("/", " ")
            estimates.append([name, v.mean, v.sd, f"[{v.lo:.5f}, {v.hi:.5f}]", v.seed0, v.seed1, v.seed2])
        doc.table(title + " on GridSybil", ["AUROC or contrast", "Mean", "SD", "95% CI", "Seed 0", "Seed 1", "Seed 2"], estimates)
    doc.lines.extend(["The T48 minus T64 interval excludes zero, but the T5 minus T64 interval includes zero. "
                      "The six estimates show no monotone advantage for short prefixes. "
                      "The supervised minus mixed reconstruction interval just crosses zero. "
                      "This does not establish equivalence.", ""])
    transfer = pd.read_csv(HERE / "transfer.csv")
    overlap = pd.read_csv(HERE / "overlap.csv")
    doc.table("Sender audit before and after restriction",
              ["Class", "Head", "Partition", "Source", "Prior shared senders", "Prior affected windows",
               "Retained senders", "Retained windows", "Retained overlap"],
              overlap.values.tolist())
    doc.lines.extend(["Prior counts use the expanded T32 comparison. Manifest counts use assigned period–vehicle keys. "
                      "Observed counts use senders with at least one window in that partition. Affected windows belong to "
                      "overlapping senders and need not be identical messages. The original 45,448 negatives were already "
                      "held out, but the wider pool and the rotating positives included original validation keys. "
                      "We restricted both classes to senders assigned to both test sets and verified zero training "
                      "and validation intersections. The fixed-budget head uses a final checkpoint. Its validation "
                      "partition was excluded as well.", ""])
    doc.table("Supervised transfer on the common held-out senders",
              ["Attack", "Head", "Negatives", "Positives", "Seeds", "Raw AUROC", "Seed SD", "Length-matched AUROC", "Seed SD"],
              [[attack, regime, int(x.benign.iloc[0]), int(x.positive.iloc[0]), len(x), x.auroc.mean(), x.auroc.std(),
                x.matched.mean(), x.matched.std()] for (attack, regime), x in transfer.groupby(["attack", "regime"])])
    doc.lines.extend(["Each pair uses identical window IDs. The original head uses a sigmoid probability, mixed scaling "
                      "and validation selection. The fixed-budget head uses a logit, benign scaling, different training "
                      "membership and the final checkpoint. Higher scores indicate attack for both. The full-population "
                      "fixed-budget summaries elsewhere use the fixed model’s own test set. Only the restricted table "
                      "above compares the two heads.", ""])
    folds = pd.read_csv(HERE / "folds.csv")
    doc.table("Diagnostic pooling sensitivity", ["Attack", "Diagnostic", "Pooled AUROC", "Within AUROC", "Pooled recall", "Within recall"],
              [[x.attack, x.score.replace("length_start", "Base").replace("+oc_convae", " + ConvAE").replace("+timesnet_pt", " + kNN"),
                x.pooled_auc, x.within_auc, x.pooled_recall, x.within_recall] for x in folds.itertuples()])
    doc.lines.extend(["Within-fold estimates average five equally weighted held-out folds. Each fold has its own attainable "
                      "1% false-positive cap with ties intact. Pooled estimates use one cap across predictions. "
                      "Both are supervised diagnostics. The comparison changes threshold selection as well as pooling. "
                      "The spline ranks still use the full unlabeled evaluation population.", ""])
    banks = pd.read_csv(HERE / "banks.csv")
    doc.table("Reference bank sensitivity", ["Attack", "Encoder / bank or contrast", "Seed 1", "Seed 2", "Mean AUROC or difference", "95% CI"],
              [[x.attack, x.name, x.seed1, x.seed2, x.mean, f"[{x.lo:.4f}, {x.hi:.4f}]"] for x in banks.itertuples()])
    doc.lines.extend(["The bank comparison uses 200,000 rows per bank. Each contrast is clean minus mixed under a fixed encoder. "
                      "Positive contrasts favor the benign bank. The two seeds cannot characterize optimization uncertainty.", ""])
    singleton = pd.read_csv(HERE / "singleton.csv", dtype={"period": str})
    doc.table("Benign singleton rate by period", ["Period", "Senders", "Windows", "Singletons", "Rate", "95% CI"],
              [[x.period, x.senders, x.windows, x.singleton, x.rate, f"[{x.lo:.4f}, {x.hi:.4f}]"] for x in singleton.itertuples()])
    ghost = pd.read_csv(HERE / "decomposition.csv")
    doc.table("Clean TimesNet kNN-5 on GridSybil", ["Seed", "Ghost windows", "Ghost AUROC", "Genuine windows", "Genuine AUROC", "Overall"],
              [[x.seed, x.ghost_n, x.ghost, x.genuine_n, x.genuine, x.overall] for x in ghost.itertuples()])
    doc.lines.extend(["The same benign negatives enter both subgroup comparisons. Weighting ghost AUROC by 22,427/28,087 "
                      "and genuine AUROC by 5,660/28,087 reproduces the full AUROC for each seed to absolute tolerance 1e-12.", ""])
    for p in sorted(HERE.glob("*.csv")):
        content = base64.b64encode(p.read_bytes()).decode()
        doc.lines.extend([f'<a download="{p.name}" href="data:text/csv;base64,{content}">Download {p.name}</a>', ""])
