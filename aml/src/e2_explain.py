"""E2 Elliptic hybrid CloudEncoderND nearest-prototype explainability probe.

Reproducible producer — the probe that once existed as a one-off (uncommitted)
script is now part of the repo. Everything below reuses `e2_elliptic.py`'s
committed machinery (sample/split/scale/hybrid training); this script itself
adds only the embedding/prototype/PCA/probe-selection steps.

Protocol (canonical):
1. Same Elliptic sample/split as `e2_elliptic.py` (seed 20261016, stratified
   node-level 60/20/20; prototypes fit on train only).
2. Hybrid regime (CloudEncoderND + QCloudWeight, 24 tokens) — identical loop
   to `e2_elliptic._cloud_fit("hybrid", ...)`.
3. Hybrid CloudEncoderND embeddings of train/test clouds via
   `model.points_for` + `model.encoder` (48-dim).
4. Prototypes = class mean of train embeddings (licit/illicit), Euclidean.
5. Nearest-prototype classification on test → accuracy (overall + per-class).
6. PCA-2 fit on train embeddings only → variance ratio; test/probe pca2.
7. Probes = per true class (licit + illicit), the correct-matching test nodes
   with the largest margin (|second - nearest|).

Caveat (same as e2_elliptic): one-hop graph features are transductive; the source
data holds transaction nodes, not account IDs.

Run:
    python3 aml/src/e2_explain.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

SRC = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))

import e2_elliptic  # noqa: F401
from e2_elliptic import (SEED, WINDOW, POINT_DIM, _load_sample, _split, _scale,
                         _cloud_fit)


def _log(path: Path, message: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _embed(model, tokens):
    """Hybrid CloudEncoderND output for a (n, WINDOW) token matrix."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(tokens), 64):
            tok = torch.as_tensor(tokens[start:start + 64], dtype=torch.long)
            pts = model.points_for(tok)
            mask = torch.ones(pts.shape[:2], dtype=torch.bool, device=pts.device)
            out.append(model.encoder(pts, mask).cpu().numpy())
    return np.concatenate(out)


def run(data_dir=None, out_path=None, log_path=None, n_accounts=2000):
    project = ROOT / "aml"
    data_dir = Path(data_dir or project / "data" / "elliptic")
    out_path = Path(out_path or project / "results" / "e2_explain.json")
    log_path = Path(log_path or project / "logs" / "run_e2_explain.log")
    for directory in (out_path.parent, log_path.parent):
        directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    _log(log_path, f"=== {datetime.now().date()} E2 Elliptic explainability probe; CPU; seed={SEED}; sample={n_accounts} ===")

    loaded = _load_sample(data_dir, n_accounts=n_accounts)
    clouds, labels, target_ids = loaded["clouds"], loaded["labels"], loaded["target_ids"]
    train_ids, val_ids, test_ids = _split(clouds, labels)
    train_clouds, val_clouds, test_clouds = _scale(
        clouds[train_ids], clouds[val_ids], clouds[test_ids])
    y_train, y_val, y_test = labels[train_ids], labels[val_ids], labels[test_ids]

    cluster = MiniBatchKMeans(n_clusters=24, random_state=SEED, n_init=2, batch_size=512)
    cluster.fit(train_clouds.reshape(-1, POINT_DIM))
    train_tokens = cluster.predict(train_clouds.reshape(-1, POINT_DIM)).reshape(-1, WINDOW)
    val_tokens = cluster.predict(val_clouds.reshape(-1, POINT_DIM)).reshape(-1, WINDOW)
    test_tokens = cluster.predict(test_clouds.reshape(-1, POINT_DIM)).reshape(-1, WINDOW)

    hybrid, model = _cloud_fit("hybrid", train_clouds, train_tokens, y_train,
                               val_clouds, val_tokens, y_val,
                               test_clouds, test_tokens, y_test)
    _log(log_path, f"hybrid trained: test ROC={hybrid['test']['auc_roc']:.4f}, PR={hybrid['test']['auc_pr']:.4f}")

    train_emb = _embed(model, train_tokens)
    test_emb = _embed(model, test_tokens)

    protos = np.stack([train_emb[y_train == 0].mean(axis=0),
                       train_emb[y_train == 1].mean(axis=0)], axis=0)

    # distance (2 classes × n test)
    dists = np.stack([np.linalg.norm(test_emb - protos[k], axis=1) for k in range(2)], axis=1)
    nearest = dists.argmin(axis=1)
    correct = (nearest == y_test)
    accuracy = float(correct.mean())
    licit_acc = float(correct[y_test == 0].mean())
    illicit_acc = float(correct[y_test == 1].mean())

    pca = PCA(n_components=2, random_state=SEED)
    pca.fit(train_emb)
    var_ratio = [float(v) for v in pca.explained_variance_ratio_]
    test_pca = pca.transform(test_emb)
    proto_pca = pca.transform(protos)

    margin = np.abs(dists[:, 0] - dists[:, 1])

    def _probe_row(idx):
        node = str(int(target_ids[test_ids[idx]]))
        true = int(labels[test_ids[idx]])
        nb = int(nearest[idx])
        second = 1 - nb
        d = dists[idx]
        raw_chain = clouds[test_ids[idx], -7:]
        obs = (f"1-hop işlem-komşuluğu proxy: observed_hop_count={raw_chain[1]:.0f}, "
               f"hop_completion_ratio={raw_chain[2]:.3f}, max_counterparty_degree={raw_chain[4]:.0f}, "
               f"counterparty_transition_rate={raw_chain[5]:.3f}, dwell_time_cv={raw_chain[6]:.3f}; "
               "özellikler anonimleştirilmiş, ham tutar ve hesap kimliği mevcut değil.")
        return {
            "transaction_node_id": node,
            "true_label": "licit" if true == 0 else "illicit",
            "nearest_prototype": "licit" if nb == 0 else "illicit",
            "nearest_prototype_distance": float(d[nb]),
            "second_prototype": "licit" if second == 0 else "illicit",
            "second_prototype_distance": float(d[second]),
            "nearest_prototype_correct": bool(nb == true),
            "pca2": [float(test_pca[idx][0]), float(test_pca[idx][1])],
            "observable_reason": obs,
            "caveat": "Nearest-centroid rationale is descriptive, not a calibrated AML/SAR decision.",
        }

    # probe selection: per true class, best correct node by margin (largest gap)
    probes = []
    for label in (1, 0):  # illicit first (as in the committed probe), then licit
        candidates = [i for i in np.flatnonzero(correct & (y_test == label))]
        if candidates:
            best = max(candidates, key=lambda i: margin[i])
        else:
            fallback = [i for i in np.flatnonzero(y_test == label)]
            best = max(fallback, key=lambda i: margin[i])
        probes.append(_probe_row(best))

    test_points = []
    for idx in range(len(test_ids)):
        true = int(y_test[idx])
        nb = int(nearest[idx])
        test_points.append({
            "transaction_node_id": str(int(target_ids[test_ids[idx]])),
            "true_label": "licit" if true == 0 else "illicit",
            "nearest_prototype": "licit" if nb == 0 else "illicit",
            "pca2": [float(test_pca[idx][0]), float(test_pca[idx][1])],
        })

    result = {
        "experiment": "E2 Elliptic hybrid CloudEncoderND nearest-prototype explainability probe",
        "data": "Elliptic transaction-node/account-proxy clouds",
        "protocol": {
            "device": "cpu",
            "seed": SEED,
            "sampled_labeled_nodes": len(labels),
            "window_K": WINDOW,
            "split": "same stratified node-level 60/20/20 as e2_elliptic; prototypes fit on train only",
            "embedding": "hybrid CloudEncoderND output; class centroid / Euclidean distance",
            "caveat": "one-hop graph features are transductive; source data has transaction nodes, not account IDs",
        },
        "summary": {
            "test_n": int(len(test_ids)),
            "test_illicit_n": int(y_test.sum()),
            "heldout_nearest_prototype_accuracy": accuracy,
            "class_nearest_prototype_accuracy": {"licit": licit_acc, "illicit": illicit_acc},
            "pca2_train_variance_ratio": var_ratio,
            "probes": probes,
        },
        "region_map_data": {
            "projection": "PCA-2 fit on train embeddings only",
            "test_points": test_points,
            "prototype_points": [
                {"label": "licit", "pca2": [float(proto_pca[0][0]), float(proto_pca[0][1])]},
                {"label": "illicit", "pca2": [float(proto_pca[1][0]), float(proto_pca[1][1])]},
            ],
        },
        "outputs": {
            "log": str(log_path),
            "source_metrics": str(project / "results" / "e2_elliptic.json"),
            "producer": "aml/src/e2_explain.py",
            "probe_selection": "largest margin (|second - nearest|), correct-only per true class",
            "note": ("Reproducible producer. Supersedes the one-off run from 2026-10-17 (no producer was committed; "
                     "values are NOT identical by construction — probe nodes, PCA/selection rule and the "
                     "train-time 3D-embedding stochastic order differ from that run)."),
        },
    }
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log(log_path, f"nearest-prototype heldout accuracy={accuracy:.4f}; licit={licit_acc:.4f}; illicit={illicit_acc:.4f}; test={len(test_ids)}")
    _log(log_path, f"saved {out_path}; probes={len(probes)}; elapsed_sec={time.time() - started:.1f}")
    return result


if __name__ == "__main__":
    run()
