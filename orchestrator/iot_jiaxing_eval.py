"""Evaluate post-session EV triage ranking on the Jiaxing Dataset.zip (Figshare 28182251 v3).

Run with an analysis environment containing pandas, NumPy and scikit-learn.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ENERGY = "Transaction power/kwh"
DISTRICT = "District Name"
POST = "Charging Post ID"
START, END = "Start Time", "End Time"
ABNORMAL, SYSTEM_ISSUE = "is_abnormal", "is_system_issue"
DURATION = "duration_seconds"
WINDOWS = (30, 180)


def evaluate(path):
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score

    with zipfile.ZipFile(path) as archive, archive.open("Dataset/Charging_Data.csv") as source:
        data = pd.read_csv(source, encoding="gb18030", usecols=[
            START, END, POST, DISTRICT, ENERGY, ABNORMAL, SYSTEM_ISSUE,
        ])
    for name in (START, END):
        data[name] = pd.to_datetime(data[name].str.strip(), format="%Y-%m-%d %H:%M:%S", errors="coerce")
    data[DURATION] = (data[END] - data[START]).dt.total_seconds()
    data[ENERGY] = pd.to_numeric(data[ENERGY], errors="coerce")
    valid = data[DURATION].ge(0) & data[ENERGY].ge(0) & np.isfinite(data[ENERGY])
    clean = data.loc[valid].sort_values(END, kind="stable").copy()
    if clean.empty or clean[[DISTRICT, POST]].isna().any().any():
        raise ValueError("Missing usable session or charger-location data")
    if not clean[[ABNORMAL, SYSTEM_ISSUE]].isin([0, 1]).all().all():
        raise ValueError("Expected binary Jiaxing session labels")

    context = [f"previous_{window}m_{stat}" for window in WINDOWS
               for stat in ("count", "short_fraction", "mean_kwh")]
    clean[context] = np.nan
    for _, post in clean.groupby([DISTRICT, POST], sort=False):
        timestamps = post[END].to_numpy(dtype="datetime64[s]").astype("int64")
        # Exclude this session and any other session with the same completion time.
        end = np.searchsorted(timestamps, timestamps, side="left")
        short = np.r_[0, np.cumsum(post[DURATION].lt(120).to_numpy())]
        energy = np.r_[0, np.cumsum(post[ENERGY].to_numpy())]
        for window in WINDOWS:
            start = np.searchsorted(timestamps, timestamps - window * 60)
            count = end - start
            clean.loc[post.index, f"previous_{window}m_count"] = count
            for name, total in (("short_fraction", short), ("mean_kwh", energy)):
                clean.loc[post.index, f"previous_{window}m_{name}"] = np.divide(
                    total[end] - total[start], count, out=np.full(len(post), np.nan), where=count > 0,
                )

    cutoff = clean[END].iloc[int(len(clean) * .7)]
    early = clean[clean[END] < cutoff]
    late = clean[clean[START] >= cutoff]
    baselines = [DURATION, ENERGY]
    districts = {}
    for district in sorted(clean[DISTRICT].unique()):
        train = early[early[DISTRICT] != district]
        test = late[late[DISTRICT] == district]
        budget = len(test) // 10
        if not budget or train[ABNORMAL].nunique() != 2 or test[ABNORMAL].nunique() != 2:
            raise ValueError(f"Insufficient labeled sessions for district {district}")
        variants = {}
        selected_positives = {}
        rank_orders = {}
        for label, features in (("base", baselines), ("context", baselines + context)):
            model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=0)
            model.fit(train[features], train[ABNORMAL])
            scores = model.predict_proba(test[features])[:, 1]
            rank_orders[label] = np.argsort(-scores, kind="stable")
            reviewed = test.iloc[rank_orders[label][:budget]]
            selected_positives[label] = reviewed.groupby(POST)[ABNORMAL].sum()
            variants[label] = {
                "average_precision": average_precision_score(test[ABNORMAL], scores),
                "abnormal_found": int(reviewed[ABNORMAL].sum()),
                "system_issue_found": int(reviewed[SYSTEM_ISSUE].sum()),
            }
        posts = test[POST].drop_duplicates()
        delta_by_post = (
            selected_positives["context"].reindex(posts, fill_value=0)
            - selected_positives["base"].reindex(posts, fill_value=0)
        ).to_numpy()
        interval = None
        reranked_interval = None
        if len(posts) > 1:
            # Resample posts after ranking, keeping the two fixed review lists paired.
            rng = np.random.default_rng(0)
            draws = rng.integers(len(posts), size=(2000, len(posts)))
            totals = delta_by_post[draws].sum(axis=1)
            interval = np.quantile(totals, [.025, .975]).tolist()
            # Weight each session by the number of copies of its post in the draw.
            # Each model then spends 10% of the resulting reviewable sessions.
            post_codes = pd.Index(posts).get_indexer(test[POST])
            truth = test[ABNORMAL].to_numpy()
            post_sizes = np.bincount(post_codes, minlength=len(posts))
            ranked = [(post_codes[order], truth[order]) for order in rank_orders.values()]
            precision_deltas = []
            for draw in draws:
                counts = np.bincount(draw, minlength=len(posts))
                review_count = int(counts @ post_sizes) // 10
                if not review_count:
                    continue
                found = []
                for codes, labels in ranked:
                    copies = counts[codes]
                    preceding = np.cumsum(copies) - copies
                    selected = np.clip(review_count - preceding, 0, copies)
                    found.append(int(selected @ labels))
                precision_deltas.append((found[1] - found[0]) / review_count)
            if precision_deltas:
                reranked_interval = np.quantile(precision_deltas, [.025, .975]).tolist()
        districts[str(district)] = {
            "train_rows": len(train), "test_rows": len(test), "budget": budget,
            "abnormal_total": int(test[ABNORMAL].sum()),
            "system_issue_total": int(test[SYSTEM_ISSUE].sum()), "variants": variants,
            "paired_post_bootstrap": {
                "posts": len(posts), "abnormal_found_delta": int(delta_by_post.sum()),
                "fixed_ranking_delta_percentile_95": interval,
                "reranked_precision_delta_percentile_95": reranked_interval,
            },
        }
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "input_sha256": digest, "rows": len(data), "excluded_invalid": len(data) - len(clean),
        "excluded_at_cutoff": len(clean) - len(early) - len(late),
        "cutoff": str(cutoff), "districts": districts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(args.archive)
    except (ImportError, KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
