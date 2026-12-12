"""Reliability of feedback sources per source x context with empirical-Bayes shrinkage (Ctx-EB).

Port (pure stdlib) of `eb_context_reliability` from ../noise_robust_feedback/nrf/reliability.py
(NRF project: "Trust Before Learning: When Does Context-Aware Reliability Help Small Agents Learn from Noisy
Corrective Feedback?"). Idea: an unverified signal from source s in context c is right with probability q[s,c];
estimate q from the signals of s that were later VERIFIED (outcome feedback on the same target):

  mu            global verified agreement rate (Laplace)
  q_src, q_ctx  Beta-smoothed agreement per source and per context, leave-one-out on verified rows
  prior[s,c]    sigmoid(logit q_src + logit q_ctx - logit mu)          (additive-logit prior)
  q[s,c]        cell agreement shrunk toward prior[s,c]
  shrinkage strengths m_src, m_ctx, m_cell chosen by maximising the beta-binomial marginal likelihood of the
  verified counts (large m <=> no evidence of group-level variation -> falls back to the global rate).

The Ctx-EB baseline retains device type and task type. Hybrid and verification add finding kind when available.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from hashlib import sha256

from .learn_store import feedback_context, verification_ref, verified_outcomes

EPS = 1e-4
M_GRID = (0.5, 1, 2, 4, 8, 16, 32, 64, 128, 512, 4096)
DEFAULT_METHOD = "ctx_eb"
DEFAULT_RHO_THRESHOLD = .25
WEIGHTING_METHODS = ("naive", "verified_only", "ctx_eb", "small_loss", "hybrid", "hybrid_rho")
SCORE_CUTS = (.35, .50, .65, .80)


def detector_score(finding: dict, interval: float) -> float | None:
    """Normalize detector statistics into a fixed strength proxy before calibration."""
    kind, stats = finding["kind"], finding["stats"]
    if kind == "drift":
        strength = abs(stats["shift"]) / max(stats["sd"], 1e-9) / 5
    elif kind == "spike":
        strength = stats["z"] / 10
    elif kind == "stuck":
        strength = stats["duration_s"] / interval / 12
    elif kind == "gap":
        strength = stats["gap_s"] / interval / 5
    elif kind == "noise":
        strength = stats["samples"] / 24
    else:
        return None
    return strength / (1 + strength)


def _logit(p: float) -> float:
    p = min(1 - EPS, max(EPS, p))
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    exp = math.exp(-abs(z))
    return 1 / (1 + exp) if z >= 0 else exp / (1 + exp)


def _betaln(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _eb_strength(groups: dict[str, tuple[float, float, float]]) -> float:
    """groups: key -> (correct, n_verified, prior_mean). argmax_m beta-binomial marginal likelihood."""
    g = [(c, n, min(1 - 1e-3, max(1e-3, mu))) for c, n, mu in groups.values() if n > 0]
    if not g:
        return float(M_GRID[-1])
    best, best_m = -math.inf, M_GRID[-1]
    for m in M_GRID:
        ll = sum(_betaln(c + m * mu, n - c + m * (1 - mu)) - _betaln(m * mu, m * (1 - mu)) for c, n, mu in g)
        if ll > best + 1e-12:
            best, best_m = ll, m
    return float(best_m)


def _loo_rates(keys, corr, ver, prior, m):
    c_sum, n_sum = defaultdict(float), defaultdict(float)
    for k, c, v in zip(keys, corr, ver):
        if v:
            c_sum[k] += c
            n_sum[k] += 1
    out = []
    for k, c, v, p in zip(keys, corr, ver, prior):
        cs, ns = c_sum[k] - (c if v else 0), n_sum[k] - (1 if v else 0)
        out.append((cs + m * p) / (ns + m))
    return out


def ctx_eb(obs: list[dict]) -> tuple[list[float], dict]:
    """obs rows: {"source", "context", "label" (0/1 the source's claim), "verified_label" (0/1 or None)}.
    Returns per-row reliability q (probability the row's label is right) and the chosen strengths."""
    if not obs:
        return [], {"mu": None}
    ver = [o.get("verified_label") in (0, 1) for o in obs]
    corr = [1.0 if v and o["label"] == o["verified_label"] else 0.0 for o, v in zip(obs, ver)]
    nv = sum(ver)
    mu = (sum(corr) + 1.0) / (nv + 2.0)
    src = [str(o["source"]) for o in obs]
    ctx = [str(o["context"]) for o in obs]
    cell = list(zip(src, ctx))
    mu_row = [mu] * len(obs)

    def groups(keys, prior):
        acc: dict[object, list[float]] = {}
        for k, c, v, p in zip(keys, corr, ver, prior):
            a = acc.setdefault(k, [0.0, 0.0, 0.0, 0.0])
            a[0] += c if v else 0
            a[1] += 1 if v else 0
            a[2] += p
            a[3] += 1
        return {k: (a[0], a[1], a[2] / a[3]) for k, a in acc.items()}

    m_src = _eb_strength(groups(src, mu_row))
    m_ctx = _eb_strength(groups(ctx, mu_row))
    q_src = _loo_rates(src, corr, ver, mu_row, m_src)
    q_ctx = _loo_rates(ctx, corr, ver, mu_row, m_ctx)
    prior = [_sigmoid(_logit(a) + _logit(b) - _logit(mu)) for a, b in zip(q_src, q_ctx)]
    m_cell = _eb_strength(groups(cell, prior))
    q = _loo_rates(cell, corr, ver, prior, m_cell)
    return q, {"mu": round(mu, 4), "n_verified": nv, "m_src": m_src, "m_ctx": m_ctx, "m_cell": m_cell}


def build_observations(feedback: list[dict], *, correction_reviews: bool = False,
                       include_finding: bool = False) -> list[dict]:
    """Join unverified signals with later verified outcomes on the same target_ref."""
    truth = verified_outcomes(feedback)
    corrections = verified_outcomes(feedback, corrections=True) if correction_reviews else {}
    obs = []
    for f in feedback:
        if f["signal"] == "outcome" or f["label"] is None:
            continue
        target = verification_ref(f)
        verified_label = truth.get(target)
        if correction_reviews and f.get("corrected_output"):
            target = f"feedback:{f['id']}"
            acceptance = corrections.get(target)
            verified_label = None if acceptance is None else (f["label"] if acceptance else 1 - f["label"])
        obs.append({"id": f["id"], "source": f["source_id"],
                    "context": feedback_context(f, include_finding=include_finding),
                    "target": target, "detector_score": f.get("detector_score"),
                    "label": int(f["label"]), "verified_label": f["label"] if f["verified"] else verified_label})
    return obs


def _verified(row: dict) -> bool:
    return row.get("verified_label") in (0, 1)


def _folds(obs: list[dict], n: int) -> list[list[int]]:
    groups = defaultdict(list)
    for i, row in enumerate(obs):
        groups[str(row.get("target", row.get("id", i)))].append(i)
    folds = [[] for _ in range(n)]
    for i, key in enumerate(sorted(groups, key=lambda ref: sha256(ref.encode()).digest())):
        folds[i % n].extend(groups[key])
    return folds


def _bin(score: float) -> int:
    return sum(score >= cut for cut in SCORE_CUTS)


def _learner_agreement(train: list[dict], rows: list[dict]) -> list[float | None]:
    positives, counts = Counter(), Counter()
    for row in train:
        score = row.get("detector_score")
        if score is not None and _verified(row):
            bucket = _bin(score)
            positives[bucket] += row["verified_label"]
            counts[bucket] += 1
    global_rate = (sum(positives.values()) + 1) / (sum(counts.values()) + 2)
    result = []
    for row in rows:
        score = row.get("detector_score")
        if score is None:
            result.append(None)
            continue
        bucket = _bin(score)
        rate = (positives[bucket] + 4 * global_rate) / (counts[bucket] + 4)
        result.append(rate if row["label"] == 1 else 1 - rate)
    return result


def small_loss(obs: list[dict]) -> list[float]:
    """Soft small-loss weighting from target-grouped, cross-fitted detector agreement."""
    weights = [.5] * len(obs)
    for held in _folds(obs, 3):
        exclude = set(held)
        train = [row for i, row in enumerate(obs) if i not in exclude]
        agree = _learner_agreement(train, [obs[i] for i in held])
        for i, value in zip(held, agree):
            if value is not None:
                weights[i] = value
    return weights


def _calibrate_product(examples: list[tuple[float, int]]) -> tuple[float, float] | None:
    """Ridge logistic calibration of logit(Ctx-EB prior × learner agreement)."""
    if len(examples) < 12 or len({label for _, label in examples}) < 2:
        return None
    xs = [(_logit(product), label) for product, label in examples]
    intercept, slope = 0.0, 0.0
    for _ in range(60):
        errors = [(_sigmoid(intercept + slope * x) - y, x) for x, y in xs]
        intercept -= .1 * sum(err for err, _ in errors) / len(xs)
        slope -= .1 * (sum(err * x for err, x in errors) + slope) / len(xs)
    return intercept, slope


def _held_features(obs: list[dict], held: list[int]) -> tuple[list[float], list[float | None]]:
    exclude = set(held)
    masked = [dict(row, verified_label=None) if i in exclude else row for i, row in enumerate(obs)]
    priors, _ = ctx_eb(masked)
    agreement = _learner_agreement(masked, [obs[i] for i in held])
    return [priors[i] for i in held], agreement


def hybrid(obs: list[dict]) -> list[float]:
    """Calibrate the NRF prior × learner signal with verified, out-of-fold examples only."""
    weights = [.5] * len(obs)
    for held in _folds(obs, 3):
        if not held:
            continue
        held_set = set(held)
        train = [row for i, row in enumerate(obs) if i not in held_set]
        examples = []
        for inner in _folds(train, 2):
            priors, agreement = _held_features(train, inner)
            for i, prior, agree in zip(inner, priors, agreement):
                row = train[i]
                if agree is not None and _verified(row):
                    examples.append((prior * agree, int(row["label"] == row["verified_label"])))
        calibration = _calibrate_product(examples)
        priors, agreement = _held_features(obs, held)
        for i, prior, agree in zip(held, priors, agreement):
            if calibration is None or agree is None:
                weights[i] = prior
            else:
                intercept, slope = calibration
                weights[i] = _sigmoid(intercept + slope * _logit(prior * agree))
    return weights


def feedback_weights(feedback: list[dict], method: str = DEFAULT_METHOD,
                     rho_threshold: float | None = None, *, correction_reviews: bool = False) -> dict[int, float]:
    """Weights before decay. Linked outcomes train reliability and enter distillation independently."""
    if method not in WEIGHTING_METHODS:
        raise ValueError(f"unknown reliability method: {method}")
    rho_threshold = DEFAULT_RHO_THRESHOLD if rho_threshold is None else rho_threshold
    if not 0 < rho_threshold <= 1:
        raise ValueError("rho threshold must be in (0, 1]")
    if method in ("naive", "verified_only"):
        return {row["id"]: float(method == "naive" or bool(row["verified"])) for row in feedback}
    obs = build_observations(feedback, correction_reviews=correction_reviews, include_finding=method != "ctx_eb")
    if method == "small_loss":
        estimates = small_loss(obs)
    elif method in ("hybrid", "hybrid_rho"):
        estimates = hybrid(obs)
    else:
        estimates, _ = ctx_eb(obs)
    by_id = {row["id"]: value for row, value in zip(obs, estimates)}
    cells = Counter((row["source"], row["context"]) for row in obs)
    verified = Counter((row["source"], row["context"]) for row in obs if _verified(row))
    for row in feedback:
        row_id = row["id"]
        cell = row["source_id"], feedback_context(row)
        if row["verified"]:
            by_id[row_id] = 1.0
        elif method == "hybrid_rho" and cells[cell] and verified[cell] / cells[cell] >= rho_threshold:
            by_id[row_id] = 0.0
        else:
            by_id.setdefault(row_id, .5)
    return by_id


def reliability_table(feedback: list[dict]) -> tuple[dict[int, float], list[dict], dict]:
    """Returns (q per feedback id, per source x context summary, info)."""
    obs = build_observations(feedback)
    q, info = ctx_eb(obs)
    by_id = {o["id"]: qq for o, qq in zip(obs, q)}
    cells: dict[tuple, dict] = {}
    for o, qq in zip(obs, q):
        c = cells.setdefault((o["source"], o["context"]), {"source": o["source"], "context": o["context"],
                                                          "n": 0, "n_verified": 0, "agree": 0, "q_sum": 0.0})
        c["n"] += 1
        c["q_sum"] += qq
        if o["verified_label"] is not None:
            c["n_verified"] += 1
            c["agree"] += int(o["label"] == o["verified_label"])
    table = [{**{k: v for k, v in c.items() if k != "q_sum"}, "q": round(c["q_sum"] / c["n"], 3)}
             for c in cells.values()]
    return by_id, sorted(table, key=lambda r: (r["source"], r["context"])), info
