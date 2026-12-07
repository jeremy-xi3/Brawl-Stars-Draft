import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

T1 = ["t1_b0_name", "t1_b1_name", "t1_b2_name"]
T2 = ["t2_b0_name", "t2_b1_name", "t2_b2_name"]
ART = Path(__file__).parent / "artifacts"


import gzip

def load_artifacts(folder=ART):
    with open(Path(folder) / "meta.json") as f:
        meta = json.load(f)
    with gzip.open(Path(folder) / "model.txt.gz", "rt") as f:
        booster = lgb.Booster(model_str=f.read())
    return booster, meta


def build_features(df, meta):
    bnames, classes, tags = meta["bnames"], meta["classes"], meta["tags"]
    bc = {k.upper(): v for k, v in meta["brawler_class"].items()}
    map_type = meta["map_type"]

    bidx = {b: i for i, b in enumerate(bnames)}
    cidx = {c: i for i, c in enumerate(classes)}
    tidx = {t: i for i, t in enumerate(tags)}
    midx = {m: i for i, m in enumerate(map_type)}
    n = len(df)

    # brawler -> class membership
    B = np.zeros((len(bnames), len(classes)))
    for b, cl in bc.items():
        for c in cl:
            B[bidx[b], cidx[c]] = (1 / len(cl)) if meta["fractional"] else 1

    # map -> tags
    T = np.zeros((len(map_type), len(tags)))
    for m, ts in map_type.items():
        for t in ts:
            T[midx[m], tidx[t]] = 1

    def codes(cols):
        out = np.column_stack([
            df[c].astype(str).str.upper().map(bidx).to_numpy(dtype=float) for c in cols
        ])
        if np.isnan(out).any():
            raise ValueError("Unknown brawler name in input")
        return out.astype(int)

    c1, c2 = codes(T1), codes(T2)
    rows = np.repeat(np.arange(n), 3)
    shape = (n, len(bnames))
    X_signed = (
        sparse.csr_matrix((np.ones(n * 3), (rows, c1.ravel())), shape=shape)
        - sparse.csr_matrix((np.ones(n * 3), (rows, c2.ravel())), shape=shape)
    )

    class_diff = B[c1].sum(axis=1) - B[c2].sum(axis=1)

    mcodes = df["map"].map(midx)
    if mcodes.isna().any():
        raise ValueError("Unknown map name in input")
    map_tags = T[mcodes.astype(int).to_numpy()]

    blocks = [class_diff] + [class_diff * map_tags[:, [j]] for j in range(len(tags))]
    X_class = sparse.csr_matrix(np.hstack(blocks))

    return sparse.hstack([X_signed, X_class]).tocsr()


def predict_match(booster, meta, team1, team2, map_name):
    """Probability that team1 beats team2, averaged over both orderings."""
    def row(a, b):
        return pd.DataFrame([{**dict(zip(T1, a)), **dict(zip(T2, b)), "map": map_name}])

    p = booster.predict(build_features(row(team1, team2), meta))[0]
    p_swapped = booster.predict(build_features(row(team2, team1), meta))[0]
    return float((p + (1 - p_swapped)) / 2)