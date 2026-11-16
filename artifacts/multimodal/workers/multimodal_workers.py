
import os
import re
import sys
import json
import time
import gc
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. GENERAL HELPER FUNCTIONS
# ============================================================

def norm_ids(s):
    return (
        s.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def file_sig(p):
    p = Path(p)
    st = p.stat()

    return {
        "name": p.name,
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns)
    }


def atomic_savez(path, **arrays):
    """
    Safely save NPZ files.

    Object arrays containing strings are converted to
    Unicode arrays to avoid requiring pickle on future loads.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.stem + ".tmp.npz")

    safe_arrays = {}

    for name, value in arrays.items():

        arr = np.asarray(value)

        if arr.dtype == object:

            flat = arr.ravel()

            if all(
                isinstance(x, (str, np.str_))
                for x in flat
            ):
                arr = arr.astype(str)

            else:
                raise TypeError(
                    f"Unexpected object array in '{name}'. "
                    "Only string object arrays can be converted safely."
                )

        safe_arrays[name] = arr

    np.savez_compressed(tmp, **safe_arrays)

    os.replace(tmp, path)


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.name + ".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2, default=str),
        encoding="utf-8"
    )

    os.replace(tmp, path)


def make_progress(total, desc, unit):

    try:
        from tqdm.auto import tqdm

        return tqdm(
            total=total,
            desc=desc,
            unit=unit,
            mininterval=2.0
        )

    except Exception:

        class _P:

            def __init__(self):
                self.n = 0

            def update(self, k):
                self.n += k
                print(
                    f"{desc}: {self.n}/{total} {unit}",
                    flush=True
                )

            def close(self):
                pass

        return _P()


# ============================================================
# 2. TENSORFLOW STRUCTURED ENCODER WORKER
# ============================================================

def run_tf(cfg):

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    out = Path(cfg["structured_out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    emb_path = out / "structured_embeddings.npz"
    x81_path = out / "structured_preprocessed_81.npz"
    w_path = out / "structured_encoder_weights.npz"
    meta_path = out / "structured_meta.json"

    sig = {
        "csv": file_sig(cfg["structured_csv"]),
        "encoder": file_sig(cfg["encoder_path"]),
        "preprocessor": file_sig(cfg["preprocessor_path"]),
        "batch_size": cfg["structured_batch_size"],
    }

    if (
        not cfg.get("force", False)
        and all(
            p.exists()
            for p in (
                emb_path,
                x81_path,
                w_path,
                meta_path
            )
        )
    ):

        if json.loads(
            meta_path.read_text(encoding="utf-8")
        ).get("signature") == sig:

            print(
                "TF worker: cached structured embeddings are valid; nothing to do.",
                flush=True
            )

            return 0

    import pickle
    import sklearn
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")

    print(
        "TensorFlow:",
        tf.__version__,
        "| GPUs:",
        [g.name for g in gpus],
        flush=True
    )

    if cfg.get("require_tf_gpu", False) and not gpus:

        print(
            "ERROR: REQUIRE_TF_GPU is True but TensorFlow sees no GPU.",
            flush=True
        )

        return 3

    for g in gpus:

        try:
            tf.config.experimental.set_memory_growth(
                g, True
            )

        except Exception as e:

            print(
                "Could not set memory growth:",
                e,
                flush=True
            )

    device = "/GPU:0" if gpus else "/CPU:0"

    print(
        "TensorFlow worker device:",
        device,
        flush=True
    )

    # --------------------------------------------------------
    # Load preprocessor
    # --------------------------------------------------------

    with open(cfg["preprocessor_path"], "rb") as f:
        pre = pickle.load(f)

    features = list(pre.feature_names_in_)

    print(
        "Preprocessor expects",
        len(features),
        "raw input columns; sklearn",
        sklearn.__version__,
        flush=True
    )

    # --------------------------------------------------------
    # Load Keras encoder
    # --------------------------------------------------------

    model = tf.keras.models.load_model(
        cfg["encoder_path"],
        compile=False
    )

    in_dim = int(model.input_shape[-1])
    out_dim = int(model.output_shape[-1])

    print(
        "Encoder input dim:",
        in_dim,
        "| output dim:",
        out_dim,
        "| output layer:",
        model.layers[-1].name,
        flush=True
    )

    if (
        in_dim != cfg["expected_input_dim"]
        or out_dim != cfg["expected_embedding_dim"]
    ):

        print(
            f"ERROR: encoder is {in_dim}->{out_dim}, "
            f"expected {cfg['expected_input_dim']}->"
            f"{cfg['expected_embedding_dim']}.",
            flush=True
        )

        return 4

    # --------------------------------------------------------
    # Validate CSV
    # --------------------------------------------------------

    header = pd.read_csv(
        cfg["structured_csv"],
        nrows=0
    ).columns.tolist()

    missing = [
        c for c in ["subject_id", "diagnosed"] + features
        if c not in header
    ]

    if missing:

        print(
            "ERROR: structured CSV is missing columns:",
            missing,
            flush=True
        )

        return 5

    usecols = ["subject_id", "diagnosed"] + features

    # --------------------------------------------------------
    # Read and preprocess structured data
    # --------------------------------------------------------

    sids = []
    ys = []
    xs = []

    reader = pd.read_csv(
        cfg["structured_csv"],
        usecols=usecols,
        dtype={"subject_id": str},
        chunksize=cfg["structured_chunk_rows"]
    )

    t0 = time.time()

    for k, chunk in enumerate(reader):

        xp = pre.transform(chunk[features])

        if hasattr(xp, "toarray"):
            xp = xp.toarray()

        xp = np.asarray(xp, dtype=np.float32)

        if xp.shape[1] != in_dim:

            print(
                f"ERROR: preprocessor produced {xp.shape[1]} "
                f"columns, encoder expects {in_dim}.",
                flush=True
            )

            return 6

        sids.append(
            norm_ids(chunk["subject_id"]).to_numpy()
        )

        ys.append(
            pd.to_numeric(
                chunk["diagnosed"],
                errors="coerce"
            ).to_numpy(dtype=np.float32)
        )

        xs.append(xp)

        print(
            f"read+preprocess chunk {k}: "
            f"{sum(len(s) for s in sids)} rows",
            flush=True
        )

    sid = np.concatenate(sids)
    y = np.concatenate(ys)
    x = np.concatenate(xs)

    del sids, ys, xs
    gc.collect()

    # --------------------------------------------------------
    # Generate structured embeddings
    # --------------------------------------------------------

    pbar = make_progress(
        len(x),
        "structured encoder",
        "patient"
    )

    emb = np.zeros(
        (len(x), out_dim),
        dtype=np.float32
    )

    bs = cfg["structured_batch_size"]

    with tf.device(device):

        for i in range(0, len(x), bs):

            batch_x = x[i:i + bs]

            emb[i:i + bs] = model(
                batch_x,
                training=False
            ).numpy()

            pbar.update(len(batch_x))

    pbar.close()

    # --------------------------------------------------------
    # NumPy replica of Dense-ReLU encoder
    # --------------------------------------------------------

    dense = [
        l for l in model.layers
        if l.__class__.__name__ == "Dense"
    ]

    replica_ok = False
    replica_diff = None

    if (
        len(dense) == 2
        and all(
            getattr(l.activation, "__name__", "") == "relu"
            for l in dense
        )
    ):

        w1, b1 = dense[0].get_weights()
        w2, b2 = dense[1].get_weights()

        n_chk = min(2048, len(x))

        h = np.maximum(
            x[:n_chk] @ w1 + b1,
            0.0
        )

        ref = np.maximum(
            h @ w2 + b2,
            0.0
        )

        replica_diff = float(
            np.abs(ref - emb[:n_chk]).max()
        )

        replica_ok = replica_diff < 1e-3

        atomic_savez(
            w_path,
            W1=w1,
            b1=b1,
            W2=w2,
            b2=b2,
            replica_max_abs_diff=np.array(replica_diff)
        )

        print(
            "NumPy replica of encoder max abs diff vs Keras:",
            replica_diff,
            flush=True
        )

    else:

        print(
            "Encoder is not Dense-ReLU-Dropout-Dense-ReLU; "
            "NumPy replica skipped.",
            flush=True
        )

        atomic_savez(
            w_path,
            replica_max_abs_diff=np.array(-1.0)
        )

    # --------------------------------------------------------
    # Map preprocessed features to raw features
    # --------------------------------------------------------

    names = np.asarray(
        pre.get_feature_names_out()
    )

    cat_cols = []

    for tname, _, cols in pre.transformers_:

        if tname == "categorical":
            cat_cols = list(cols)

    raw_of = []

    for nme in names:

        if nme.startswith("numerical__"):

            raw_of.append(
                nme[len("numerical__"):]
            )

        else:

            rest = nme[len("categorical__"):]

            cands = [
                c for c in cat_cols
                if rest.startswith(c + "_")
            ]

            raw_of.append(
                max(cands, key=len)
                if cands else rest
            )

    # --------------------------------------------------------
    # Save structured embeddings
    # --------------------------------------------------------

    atomic_savez(
        emb_path,
        subject_id=sid,
        diagnosed=y,
        embedding=emb
    )

    atomic_savez(
        x81_path,
        subject_id=sid,
        x=x,
        feature_names=names,
        raw_feature=np.asarray(raw_of)
    )

    meta = {

        "signature": sig,

        "n_rows": int(len(sid)),

        "n_unique_subject_id": int(
            pd.Series(sid).nunique()
        ),

        "n_missing_label": int(
            np.isnan(y).sum()
        ),

        "input_dim": in_dim,
        "embedding_dim": out_dim,

        "output_layer": model.layers[-1].name,

        "layers": [
            (l.name, l.__class__.__name__)
            for l in model.layers
        ],

        "raw_features": features,

        "numpy_replica_ok": bool(replica_ok),

        "numpy_replica_max_abs_diff": replica_diff,

        "device": device,

        "tensorflow": tf.__version__,

        "sklearn": sklearn.__version__,

        "seconds": round(time.time() - t0, 1),
    }

    atomic_write_json(meta_path, meta)

    del model
    del x, emb

    tf.keras.backend.clear_session()
    gc.collect()

    print(
        "TF worker finished:",
        out_dim,
        "dimensional embeddings for",
        len(sid),
        "patients.",
        flush=True
    )

    return 0


# ============================================================
# 3. PUBMEDBERT CHUNKING FUNCTION
# ============================================================

def chunk_token_ids(
    token_ids,
    cls_id,
    sep_id,
    content_len,
    stride
):

    n = len(token_ids)

    chunks = []
    start = 0

    while True:

        end = min(
            start + content_len,
            n
        )

        chunks.append(
            [cls_id] + token_ids[start:end] + [sep_id]
        )

        if end >= n:
            break

        start += stride

    return chunks


# ============================================================
# 4. PYTORCH PUBMEDBERT WORKER
# ============================================================

def run_torch(cfg):

    os.environ["USE_TF"] = "0"
    os.environ["USE_TORCH"] = "1"

    os.environ.setdefault(
        "TOKENIZERS_PARALLELISM",
        "false"
    )

    out = Path(cfg["text_out_dir"])

    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    final_path = out / "text_embeddings.npz"
    meta_path = out / "text_meta.json"

    model_dir = Path(cfg["pubmedbert_dir"])

    max_len = cfg["max_len"]

    content_len = max_len - 2

    stride = content_len - cfg["overlap"]

    # --------------------------------------------------------
    # Configuration signature
    # --------------------------------------------------------

    sig = {

        "csv": file_sig(cfg["text_csv"]),

        "weights": file_sig(
            model_dir / "model.safetensors"
        ),

        "tokenizer": file_sig(
            model_dir / "tokenizer.json"
        ),

        "config": file_sig(
            model_dir / "config.json"
        ),

        "max_len": max_len,

        "overlap": cfg["overlap"],

        "stride": stride,

        "read_chunk_rows": cfg["text_read_chunk_rows"],

        "representation": "pooler_output",
    }

    # --------------------------------------------------------
    # Check final embedding cache
    # --------------------------------------------------------

    if (
        not cfg.get("force", False)
        and final_path.exists()
        and meta_path.exists()
    ):

        if json.loads(
            meta_path.read_text(encoding="utf-8")
        ).get("signature") == sig:

            print(
                "PyTorch worker: cached text embeddings "
                "are valid; nothing to do.",
                flush=True
            )

            return 0

    # --------------------------------------------------------
    # Check shard signature
    # --------------------------------------------------------

    sig_path = shard_dir / "signature.json"

    if (
        sig_path.exists()
        and json.loads(
            sig_path.read_text(encoding="utf-8")
        ) != sig
    ) or cfg.get("force", False):

        for p in shard_dir.glob("shard_*.npz"):
            p.unlink()

        print(
            "Shard cache cleared "
            "(configuration changed or force=True).",
            flush=True
        )

    atomic_write_json(sig_path, sig)

    # --------------------------------------------------------
    # Load PyTorch and Transformers
    # --------------------------------------------------------

    import torch

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )

    cuda = torch.cuda.is_available()

    use_amp = bool(
        cuda
        and torch.cuda.get_device_capability(0)[0] >= 7
    )

    print(
        "PyTorch:",
        torch.__version__,
        "| CUDA available:",
        cuda,
        "| fp16 autocast:",
        use_amp,
        flush=True
    )

    if cfg.get("require_torch_gpu", True) and not cuda:

        print(
            "ERROR: REQUIRE_TORCH_GPU is True "
            "but CUDA is unavailable.",
            flush=True
        )

        return 3

    device = torch.device(
        "cuda" if cuda else "cpu"
    )

    if cuda:

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
            flush=True
        )

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    tok = AutoTokenizer.from_pretrained(
        str(model_dir)
    )

    tok.model_max_length = int(1e9)

    cls_id = tok.cls_token_id
    sep_id = tok.sep_token_id
    pad_id = tok.pad_token_id

    # --------------------------------------------------------
    # Load fine-tuned PubMedBERT
    # --------------------------------------------------------

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir)
    )

    model.to(device)
    model.eval()

    hidden = int(model.config.hidden_size)

    print(
        "Loaded fine-tuned PubMedBERT from",
        model_dir,
        "| hidden size",
        hidden,
        "| labels",
        model.config.num_labels,
        flush=True
    )

    # --------------------------------------------------------
    # Processing configuration
    # --------------------------------------------------------

    eval_bs = cfg["text_batch_size"]

    n_rows = cfg["n_text_rows"]

    pbar = make_progress(
        n_rows,
        "PubMedBERT embeddings",
        "patient"
    )

    reader = pd.read_csv(
        cfg["text_csv"],
        usecols=[
            "subject_id",
            "text",
            "diagnosed"
        ],
        dtype={
            "subject_id": str
        },
        chunksize=cfg["text_read_chunk_rows"]
    )

    t0 = time.time()

    sanity = None

    shard_files = []

    total_chunks = 0

    # ========================================================
    # 5. PROCESS CLINICAL NOTES IN SHARDS
    # ========================================================

    for k, frame in enumerate(reader):

        spath = shard_dir / f"shard_{k:05d}.npz"

        shard_files.append(spath)

        # ----------------------------------------------------
        # REUSE EXISTING SHARD
        # ----------------------------------------------------

        if spath.exists():

            try:

                with np.load(
                    spath,
                    allow_pickle=True
                ) as cached:

                    cached_rows = len(
                        cached["subject_id"]
                    )

                    cached_chunks = int(
                        cached["n_chunks"].sum()
                    )

                if cached_rows != len(frame):

                    raise ValueError(
                        f"Cached shard {spath.name} has "
                        f"{cached_rows} rows but CSV chunk "
                        f"has {len(frame)} rows."
                    )

                total_chunks += cached_chunks

                pbar.update(len(frame))

                print(
                    f"Reusing cached shard {k}: "
                    f"{len(frame)} patients, "
                    f"{cached_chunks} chunks",
                    flush=True
                )

                continue

            except Exception as e:

                print(
                    f"Cached shard {spath.name} is invalid: {e}. "
                    "Reprocessing this shard.",
                    flush=True
                )

                spath.unlink(missing_ok=True)

        # ----------------------------------------------------
        # TOKENIZE CLINICAL NOTES
        # ----------------------------------------------------

        texts = frame["text"].astype(str).tolist()

        enc = tok(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False
        )["input_ids"]

        chunk_ids = []
        pidx = []

        for p, ids in enumerate(enc):

            for ch in chunk_token_ids(
                ids,
                cls_id,
                sep_id,
                content_len,
                stride
            ):

                chunk_ids.append(ch)
                pidx.append(p)

        pidx = np.asarray(
            pidx,
            dtype=np.int64
        )

        n_tokens = np.asarray(
            [len(e) for e in enc],
            dtype=np.int64
        )

        n_p = len(texts)

        # ----------------------------------------------------
        # SORT CHUNKS BY LENGTH
        # ----------------------------------------------------

        order = np.argsort(
            [len(c) for c in chunk_ids],
            kind="stable"
        )

        sums = np.zeros(
            (n_p, hidden),
            dtype=np.float64
        )

        psum = np.zeros(
            n_p,
            dtype=np.float64
        )

        counts = np.bincount(
            pidx,
            minlength=n_p
        )

        # ----------------------------------------------------
        # PUBMEDBERT GPU INFERENCE
        # ----------------------------------------------------

        with torch.inference_mode():

            for b in range(
                0,
                len(order),
                eval_bs
            ):

                idx = order[b:b + eval_bs]

                batch = [
                    chunk_ids[i]
                    for i in idx
                ]

                ml = max(
                    len(c)
                    for c in batch
                )

                ids_t = torch.full(
                    (len(batch), ml),
                    pad_id,
                    dtype=torch.long
                )

                mask = torch.zeros(
                    (len(batch), ml),
                    dtype=torch.long
                )

                for r, c in enumerate(batch):

                    ids_t[
                        r,
                        :len(c)
                    ] = torch.tensor(
                        c,
                        dtype=torch.long
                    )

                    mask[
                        r,
                        :len(c)
                    ] = 1

                ids_t = ids_t.to(device)
                mask = mask.to(device)

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=use_amp
                ):

                    pooled = model.bert(
                        input_ids=ids_t,
                        attention_mask=mask
                    ).pooler_output

                    logits = model.classifier(
                        model.dropout(pooled)
                    )

                    # ------------------------------------------------
                    # CLASSIFIER SANITY CHECK
                    # ------------------------------------------------

                    if sanity is None:

                        ref = model(
                            input_ids=ids_t,
                            attention_mask=mask
                        ).logits

                        sanity = float(
                            (
                                logits.float()
                                - ref.float()
                            ).abs().max().item()
                        )

                        print(
                            "Sanity: classifier(pooler_output) "
                            "vs model logits max abs diff:",
                            sanity,
                            flush=True
                        )

                # ------------------------------------------------
                # CLASS PROBABILITIES
                # ------------------------------------------------

                p1 = torch.softmax(
                    logits.float(),
                    dim=-1
                )[:, 1].cpu().numpy()

                # ------------------------------------------------
                # ACCUMULATE EMBEDDINGS
                # ------------------------------------------------

                np.add.at(
                    sums,
                    pidx[idx],
                    pooled.float().cpu().numpy()
                )

                np.add.at(
                    psum,
                    pidx[idx],
                    p1
                )

        # ----------------------------------------------------
        # CHUNK COUNTS
        # ----------------------------------------------------

        total_chunks += int(
            len(chunk_ids)
        )

        # ----------------------------------------------------
        # TEXT HASHES
        # ----------------------------------------------------

        hashes = np.asarray(
            [
                hashlib.sha1(
                    t.encode("utf-8", "ignore")
                ).hexdigest()[:16]
                for t in texts
            ],
            dtype=str
        )

        # ----------------------------------------------------
        # SAVE CURRENT SHARD
        # ----------------------------------------------------

        atomic_savez(
            spath,

            subject_id=norm_ids(
                frame["subject_id"]
            ).to_numpy(dtype=str),

            diagnosed=pd.to_numeric(
                frame["diagnosed"],
                errors="coerce"
            ).to_numpy(dtype=np.float32),

            embedding=(
                sums / counts[:, None]
            ).astype(np.float32),

            prob=(
                psum / counts
            ).astype(np.float32),

            n_chunks=counts.astype(np.int64),

            n_tokens=n_tokens,

            text_hash=hashes,
        )

        pbar.update(n_p)

        print(
            f"Saved shard {k}: "
            f"{n_p} patients | "
            f"{len(chunk_ids)} chunks",
            flush=True
        )

        del enc
        del chunk_ids
        del sums
        del psum

        gc.collect()

        if cuda:
            torch.cuda.empty_cache()

    pbar.close()

    # ========================================================
    # 6. LOAD AND CONSOLIDATE ALL SHARDS
    # ========================================================

    print(
        "\nLoading cached embedding shards...",
        flush=True
    )

    parts = [
        np.load(
            p,
            allow_pickle=True
        )
        for p in shard_files
    ]

    try:

        sid_rows = np.concatenate(
            [
                p["subject_id"]
                for p in parts
            ]
        ).astype(str)

        y_rows = np.concatenate(
            [
                p["diagnosed"]
                for p in parts
            ]
        )

        emb_rows = np.concatenate(
            [
                p["embedding"]
                for p in parts
            ]
        ).astype(np.float64)

        prob_rows = np.concatenate(
            [
                p["prob"]
                for p in parts
            ]
        ).astype(np.float64)

        nc_rows = np.concatenate(
            [
                p["n_chunks"]
                for p in parts
            ]
        )

        nt_rows = np.concatenate(
            [
                p["n_tokens"]
                for p in parts
            ]
        )

        hash_rows = np.concatenate(
            [
                p["text_hash"]
                for p in parts
            ]
        ).astype(str)

    finally:

        for p in parts:
            p.close()

        del parts

        gc.collect()

    print(
        "Shard consolidation input:",
        len(sid_rows),
        "note rows |",
        len(np.unique(sid_rows)),
        "unique patients",
        flush=True
    )

    print(
        "Total chunks across all shards:",
        int(nc_rows.sum()),
        flush=True
    )

    # --------------------------------------------------------
    # Validate chunk count
    # --------------------------------------------------------

    assert int(nc_rows.sum()) == total_chunks, (
        f"Chunk count mismatch: "
        f"loaded={int(nc_rows.sum())}, "
        f"tracked={total_chunks}"
    )

    # ========================================================
    # 7. GROUP NOTES BY PATIENT
    # ========================================================

    codes, uniques = pd.factorize(
        sid_rows
    )

    n_u = len(uniques)

    print(
        "Unique patients after grouping:",
        n_u,
        flush=True
    )

    # --------------------------------------------------------
    # Check conflicting labels
    # --------------------------------------------------------

    lab = pd.DataFrame(
        {
            "c": codes,
            "y": y_rows
        }
    ).groupby("c")["y"].nunique()

    if (lab > 1).any():

        print(
            "ERROR: patients with conflicting labels "
            "across their note rows:",
            int((lab > 1).sum()),
            flush=True
        )

        return 7

    # ========================================================
    # 8. PATIENT-LEVEL WEIGHTED EMBEDDING AGGREGATION
    # ========================================================

    w = nc_rows.astype(
        np.float64
    )

    sums = np.zeros(
        (n_u, hidden),
        dtype=np.float64
    )

    psum = np.zeros(
        n_u,
        dtype=np.float64
    )

    # --------------------------------------------------------
    # Weighted embedding accumulation
    # --------------------------------------------------------

    np.add.at(
        sums,
        codes,
        emb_rows * w[:, None]
    )

    np.add.at(
        psum,
        codes,
        prob_rows * w
    )

    n_chunks_p = np.bincount(
        codes,
        weights=w,
        minlength=n_u
    ).astype(np.int64)

    # --------------------------------------------------------
    # First note index for each patient
    # --------------------------------------------------------

    first = (
        pd.Series(np.arange(len(codes)))
        .groupby(codes)
        .first()
        .to_numpy()
    )

    sid = np.asarray(
        uniques
    ).astype(str)

    # ========================================================
    # 9. FINAL PATIENT-LEVEL ARRAYS
    # ========================================================

    arrays = {

        "subject_id": sid,

        "diagnosed": y_rows[first],

        "embedding": (
            sums / n_chunks_p[:, None]
        ).astype(np.float32),

        "prob": (
            psum / n_chunks_p
        ).astype(np.float32),

        "n_chunks": n_chunks_p,

        "n_tokens": np.bincount(
            codes,
            weights=nt_rows.astype(np.float64),
            minlength=n_u
        ).astype(np.int64),

        "n_notes": np.bincount(
            codes,
            minlength=n_u
        ).astype(np.int64),

        "text_hash": hash_rows[first],
    }

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    assert len(arrays["subject_id"]) == n_u

    assert arrays["embedding"].shape == (
        n_u,
        hidden
    )

    assert arrays["n_chunks"].sum() == total_chunks

    assert np.isfinite(
        arrays["embedding"]
    ).all(), "Non-finite values found in embeddings"

    assert np.isfinite(
        arrays["prob"]
    ).all(), "Non-finite values found in probabilities"

    assert (
        arrays["n_chunks"] > 0
    ).all(), "Patient with zero chunks detected"

    # ========================================================
    # 10. SAVE FINAL EMBEDDINGS
    # ========================================================

    atomic_savez(
        final_path,
        **arrays
    )

    print(
        "\nFinal patient-level embeddings saved:",
        final_path,
        flush=True
    )

    # ========================================================
    # 11. SAVE METADATA
    # ========================================================

    meta = {

        "signature": sig,

        "n_note_rows": int(
            len(sid_rows)
        ),

        "duplicate_note_texts": int(
            pd.Series(hash_rows).duplicated().sum()
        ),

        "patients_with_multiple_notes": int(
            (arrays["n_notes"] > 1).sum()
        ),

        "n_rows": int(
            len(sid)
        ),

        "n_unique_subject_id": int(
            pd.Series(sid).nunique()
        ),

        "total_chunks": int(
            arrays["n_chunks"].sum()
        ),

        "embedding_dim": hidden,

        "representation": (
            "pooler_output (input to the fine-tuned "
            "classification head), mean over all chunks "
            "of all notes of the patient"
        ),

        "device": str(device),

        "torch": torch.__version__,

        "sanity_head_vs_logits_max_abs_diff": sanity,

        "seconds_this_run": round(
            time.time() - t0,
            1
        ),
    }

    atomic_write_json(
        meta_path,
        meta
    )

    # ========================================================
    # 12. CLEANUP
    # ========================================================

    del model

    del emb_rows
    del prob_rows
    del sums
    del psum

    gc.collect()

    if cuda:
        torch.cuda.empty_cache()

    print(
        "\n" + "=" * 65,
        flush=True
    )

    print(
        "PYTORCH PUBMEDBERT WORKER COMPLETED SUCCESSFULLY",
        flush=True
    )

    print(
        "=" * 65,
        flush=True
    )

    print(
        "Patients:",
        len(sid),
        flush=True
    )

    print(
        "Note rows:",
        len(sid_rows),
        flush=True
    )

    print(
        "Total chunks:",
        meta["total_chunks"],
        flush=True
    )

    print(
        "Embedding dimension:",
        hidden,
        flush=True
    )

    print(
        "Device:",
        device,
        flush=True
    )

    print(
        "Final output:",
        final_path,
        flush=True
    )

    print(
        "Metadata:",
        meta_path,
        flush=True
    )

    print(
        "Time this run:",
        meta["seconds_this_run"],
        "seconds",
        flush=True
    )

    print(
        "=" * 65,
        flush=True
    )

    return 0


# ============================================================
# 13. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 3:

        print(
            "Usage: python multimodal_workers.py "
            "<tf|torch> <config.json>"
        )

        sys.exit(2)

    mode = sys.argv[1]

    cfg = json.loads(
        Path(sys.argv[2]).read_text(
            encoding="utf-8"
        )
    )

    if mode == "tf":

        sys.exit(
            run_tf(cfg)
        )

    elif mode == "torch":

        sys.exit(
            run_torch(cfg)
        )

    else:

        print(
            "Unknown mode:",
            mode
        )

        sys.exit(2)
