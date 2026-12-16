import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent
DATASET = "iitolstykh/LLMTrace_classification"
SEED = 42
MAX_CHARS = 6000
SIZES = {"train": 411440, "validation": 86696, "test": 90950}
BLOCKS = {"train": 30, "validation": 8, "test": 12}


def clean(text):
    return " ".join(text.split())[:MAX_CHARS]


def fetch_page(split, offset):
    params = urllib.parse.urlencode(
        dict(dataset=DATASET, config="default", split=split, offset=offset, length=100)
    )
    url = "https://datasets-server.huggingface.co/rows?" + params
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                rows = json.load(response)["rows"]
            if len(rows) != 100:
                raise RuntimeError(f"Expected 100 rows, got {len(rows)}")
            return [{**r["row"], "row_idx": r["row_idx"]} for r in rows]
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def collect(cache):
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    pages = [
        (s, k * 100)
        for s, n in SIZES.items()
        for k in sorted(rng.sample(range(n // 100), BLOCKS[s]))
    ]
    result = {s: [] for s in SIZES}
    with cf.ThreadPoolExecutor(max_workers=12) as executor:
        jobs = {executor.submit(fetch_page, s, o): (s, o) for s, o in pages}
        for done in cf.as_completed(jobs):
            s, o = jobs[done]
            result[s].extend(done.result())
            print("Downloaded", s, o, flush=True)
    for s in result:
        result[s].sort(key=lambda r: r["row_idx"])
    cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def prepare(raw):
    groups, hashes = set(), set()
    result, discarded = {}, {}
    for split, rows in raw.items():
        split_groups = set()
        selected = []
        reasons = Counter()
        for r in rows:
            if (
                r.get("label") not in ("human", "ai")
                or r.get("lang") not in ("ru", "eng")
                or not isinstance(r.get("text"), str)
            ):
                reasons["invalid"] += 1
                continue
            text = clean(r["text"])
            if len(text) < 20:
                reasons["short"] += 1
                continue
            group = r.get("topic_id") or None
            digest = hashlib.sha256(text.encode()).hexdigest()
            if group and group in groups:
                reasons["topic_overlap"] += 1
                continue
            if digest in hashes:
                reasons["duplicate"] += 1
                continue
            hashes.add(digest)
            if group:
                split_groups.add(group)
            selected.append(
                dict(
                    text=text,
                    label=int(r["label"] == "ai"),
                    lang=r["lang"],
                    row_idx=r["row_idx"],
                    topic_id=group,
                    sha256=digest,
                )
            )
        groups.update(split_groups)
        result[split] = selected
        discarded[split] = dict(reasons)
    return result, discarded


def scores(y, prob):
    pred = (prob >= 0.5).astype(int)
    return dict(
        n=len(y),
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1_ai=f1_score(y, pred, zero_division=0),
        f1_macro=f1_score(y, pred, average="macro", zero_division=0),
        roc_auc=roc_auc_score(y, prob),
        matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / "sample_cache.json")
    args = p.parse_args()
    raw = collect(args.cache)
    ds, discarded = prepare(raw)
    y = {s: np.array([r["label"] for r in rows]) for s, rows in ds.items()}
    x = {s: [r["text"] for r in rows] for s, rows in ds.items()}
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    max_features=60000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    max_features=30000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    start = time.monotonic()
    z = {"train": features.fit_transform(x["train"])}
    for s in ("validation", "test"):
        z[s] = features.transform(x[s])
    candidates = []
    best = None
    best_score = -1
    for c in (0.5, 2.0, 8.0):
        model = LogisticRegression(
            C=c,
            class_weight="balanced",
            max_iter=500,
            random_state=SEED,
            solver="liblinear",
        )
        model.fit(z["train"], y["train"])
        v = scores(y["validation"], model.predict_proba(z["validation"])[:, 1])
        candidates.append({"C": c, **v})
        if v["f1_macro"] > best_score:
            best_score = v["f1_macro"]
            best = model
    pipeline = Pipeline([("features", features), ("classifier", best)])
    prob = best.predict_proba(z["test"])[:, 1]
    test = scores(y["test"], prob)
    by_lang = {}
    for lang in ("ru", "eng"):
        idx = np.array([r["lang"] == lang for r in ds["test"]])
        by_lang[lang] = scores(y["test"][idx], prob[idx])
    examples = []
    for lang, label in [("ru", 0), ("ru", 1), ("eng", 0), ("eng", 1)]:
        i = next(
            i
            for i, r in enumerate(ds["test"])
            if r["lang"] == lang
            and r["label"] == label
            and len(r["text"].split()) >= 15
        )
        r = ds["test"][i]
        examples.append(
            dict(
                lang=lang,
                label=label,
                row_idx=r["row_idx"],
                prefix=" ".join(r["text"].split()[:4])[:60],
                p_ai=float(prob[i]),
                prediction=int(prob[i] >= 0.5),
            )
        )
    metadata = dict(
        dataset=DATASET,
        seed=SEED,
        block_counts=BLOCKS,
        dataset_sizes=SIZES,
        max_chars=MAX_CHARS,
        sklearn_version=sklearn.__version__,
        seconds_fit_eval=round(time.monotonic() - start, 2),
        counts={
            s: {
                "n": len(rows),
                "class": dict(Counter(str(r["label"]) for r in rows)),
                "lang": dict(Counter(r["lang"] for r in rows)),
            }
            for s, rows in ds.items()
        },
        discarded=discarded,
        features={
            name: len(transformer.vocabulary_)
            for name, transformer in features.transformer_list
        },
        candidates=candidates,
        best_C=best.C,
        test=test,
        by_lang=by_lang,
        majority_class=int(Counter(y["train"]).most_common(1)[0][0]),
        examples=examples,
    )
    majority = np.full_like(y["test"], metadata["majority_class"])
    metadata["majority_baseline"] = {
        "accuracy": accuracy_score(y["test"], majority),
        "f1_macro": f1_score(y["test"], majority, average="macro"),
    }
    (ROOT / "metrics.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        s: [
            {k: r[k] for k in ("row_idx", "sha256", "topic_id", "lang", "label")}
            for r in rows
        ]
        for s, rows in ds.items()
    }
    (ROOT / "sample_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    joblib.dump(pipeline, ROOT / "model.joblib", compress=3)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
