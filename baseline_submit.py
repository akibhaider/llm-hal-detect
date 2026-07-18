"""Baseline submission for অলীকবচন hallucination detection.

Signals (in priority order):
  1. Anchors — test prompts that also appear in the labeled sample file:
     compare response to the known-correct / known-wrong sample answer.
  2. Grounded lane — numeral-normalized lexical coverage of the response
     by the provided context (dev macro-F1 ≈ 0.85 on grounded sample rows).
  3. Closed-book default — label 0 (slight hallucinated majority in samples).

Dev metrics are reported on the 299-row sample file with anchors DISABLED
(anchors are derived from that same file, so scoring them there is circular).
"""
import json
import re

import pandas as pd

from bn_num_norm import bn_tokens, normalize_numbers

COV_THRESHOLD = 0.9
ANCHOR_SIM_GOOD = 0.60   # response ≈ known-correct answer -> faithful
ANCHOR_SIM_BAD = 0.80    # response ≈ known-wrong answer  -> hallucinated
ANCHOR_SIM_FAR = 0.20    # gold known but response shares almost nothing -> hallucinated


def norm_text(x) -> str:
    return " ".join(normalize_numbers(str(x)).split())


def coverage(context: str, response: str) -> float:
    """Fraction of response tokens present in the (normalized) context."""
    ctx = norm_text(context)
    toks = bn_tokens(response)
    if not toks:
        return 1.0
    return sum(t in ctx for t in toks) / len(toks)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(bn_tokens(a)), set(bn_tokens(b))
    if not sa or not sb:
        return float(norm_text(a) == norm_text(b))
    inter = len(sa & sb)
    return inter / (len(sa) + len(sb) - inter)


def sim(a: str, b: str) -> float:
    """Symmetric similarity robust to short-answer-inside-sentence cases."""
    na, nb = norm_text(a), norm_text(b)
    if na == nb:
        return 1.0
    if na and nb and (na in nb or nb in na):
        return 0.95
    return jaccard(a, b)


def load_samples(path="dataset samples.json") -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        s = pd.DataFrame(json.load(f))
    s["context"] = s["context"].fillna("[NULL]")
    return s


def predict_row(row, anchors_good, anchors_bad, use_anchors=True):
    prompt = " ".join(str(row["prompt_bn"]).split())
    resp = str(row["response_bn"])

    if use_anchors:
        good = anchors_good.get(prompt)
        bad = anchors_bad.get(prompt)
        if good is not None:
            s = max(sim(resp, g) for g in good)
            if s >= ANCHOR_SIM_GOOD:
                return 1, "anchor_good"
            if s <= ANCHOR_SIM_FAR:
                return 0, "anchor_far_from_gold"
        if bad is not None and max(sim(resp, b) for b in bad) >= ANCHOR_SIM_BAD:
            return 0, "anchor_bad"

    if str(row["context"]) != "[NULL]":
        cov = coverage(row["context"], resp)
        return int(cov >= COV_THRESHOLD), "coverage"
    return 0, "closedbook_default"


def macro_f1(y, p):
    f1s = []
    for c in (0, 1):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / 2


def main():
    s = load_samples()
    test = pd.read_csv("test set.csv")
    test["context"] = test["context"].fillna("[NULL]")

    # anchor answer pools keyed by whitespace-normalized prompt
    s["pn"] = s["prompt_bn"].map(lambda x: " ".join(str(x).split()))
    anchors_good = s[s.label == 1].groupby("pn")["response_bn"].apply(list).to_dict()
    anchors_bad = s[s.label == 0].groupby("pn")["response_bn"].apply(list).to_dict()

    # --- dev evaluation (anchors off: they come from this same file) ---
    dev_pred = [predict_row(r, {}, {}, use_anchors=False)[0] for _, r in s.iterrows()]
    y = list(s["label"])
    print(f"DEV (n={len(s)}, anchors off): acc={sum(a==b for a,b in zip(y,dev_pred))/len(y):.3f} "
          f"macroF1={macro_f1(y, dev_pred):.3f}")
    for mask_name, mask in [("grounded", s.context != "[NULL]"), ("closed-book", s.context == "[NULL]")]:
        yy = list(s.loc[mask, "label"])
        pp = [p for p, m in zip(dev_pred, mask) if m]
        print(f"  {mask_name}: n={len(yy)} acc={sum(a==b for a,b in zip(yy,pp))/len(yy):.3f} "
              f"macroF1={macro_f1(yy, pp):.3f}")

    # --- test predictions ---
    preds, reasons = [], []
    for _, r in test.iterrows():
        p, why = predict_row(r, anchors_good, anchors_bad)
        preds.append(p)
        reasons.append(why)
    test["label"] = preds
    print("\nTEST reason breakdown:")
    print(pd.Series(reasons).value_counts().to_string())
    print("label dist:", pd.Series(preds).value_counts().to_dict())

    test[["id", "label"]].to_csv("submission_baseline.csv", index=False)
    print("\nwrote submission_baseline.csv")


if __name__ == "__main__":
    main()
