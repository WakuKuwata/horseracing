"""Frozen, local-only text encoding and train-only text projections for189.

The encoder never learns from labels. Vocabulary, IDF and SVD are fitted on
unique nonempty documents referenced by eligible training rows before each
target year. The resulting projections are shared across model seeds.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import signal
import time
import urllib.error
import urllib.request

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from threadpoolctl import threadpool_limits

from horseracing_training.source_exclusive180.runner import _eligible

ROOT = Path(__file__).resolve().parents[2]
MODEL = "embeddinggemma:latest"
ENDPOINT = "http://127.0.0.1:11434"
EMBEDDING_DIM = 768
DIMENSIONS = 32
RANDOM_STATE = 20261117
KEYS = ("race_id", "horse_id", "horse_number", "race_date")
TEXT_SHA = "jrdb189_text_sha"
METHODS = ("H32", "T32", "E32")
COLUMNS = {
    method: tuple(f"jrdb189_{method[0].lower()}_{i:02d}" for i in range(DIMENSIONS))
    for method in METHODS
}
RECIPE = {
    "version": "jrdb-text-probe189-transform-v1",
    "dimensions": DIMENSIONS,
    "random_state": RANDOM_STATE,
    "training_corpus": "unique nonempty textSHA referenced by eligible training rows only",
    "training_corpus_order": "textSHA ascending; unweighted documents",
    "H32": {
        "analyzer": "char",
        "ngram_range": [2, 5],
        "n_features": 2**16,
        "alternate_sign": True,
        "norm": "l2",
        "lowercase": False,
    },
    "T32": {
        "analyzer": "char",
        "ngram_range": [2, 5],
        "max_features": 16384,
        "min_df": 3,
        "sublinear_tf": True,
        "norm": "l2",
        "lowercase": False,
    },
    "E32": {
        "model": MODEL,
        "embedding_dimensions": EMBEDDING_DIM,
        "truncate": False,
        "encoder_fit": False,
    },
    "svd": {"algorithm": "randomized", "n_iter": 5, "random_state": RANDOM_STATE},
    "unknown_text": "all projected dimensions NA; never remove the row",
    "maximum_transform_seconds": 600,
    "maximum_rss_bytes": 16 * 1024**3,
    "transformer_fit_count_separate_from_LightGBM": True,
}
SHA = re.compile(r"[a-f0-9]{64}")


class TransformRefused(ValueError):
    pass


def require(ok, code):
    if not ok:
        raise TransformRefused(code)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def text_sha(text):
    require(isinstance(text, str), "TEXT_STRING_REQUIRED")
    return hashlib.sha256(text.encode()).hexdigest()


def regular(path):
    p = Path(path).absolute()
    require(
        p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)),
        "TRANSFORM_REGULAR_INPUT_REQUIRED",
    )
    return p


def file_sha(path):
    with regular(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "TRANSFORM_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    value = json.loads(
        regular(path).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "TRANSFORM_NONFINITE_JSON"),
    )
    require(isinstance(value, dict), "TRANSFORM_JSON_OBJECT_REQUIRED")
    return value


def sealed(value, key):
    require(
        value.get(key) == digest({k: v for k, v in value.items() if k != key}),
        "TRANSFORM_SEAL_CHANGED",
    )
    return value


def output(path):
    p = Path(path).absolute()
    require(
        p.is_relative_to(ROOT / "artifacts/jrdb-text-probe189")
        and ".." not in p.parts
        and not any(x.is_symlink() for x in (p, *p.parents)),
        "TRANSFORM_OUTPUT_SCOPE_INVALID",
    )
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return p


def write_bytes(path, raw):
    p = output(path)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return p


def write(path, value, key):
    value = {k: v for k, v in value.items() if k != key}
    value[key] = digest(value)
    write_bytes(
        path,
        (
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode(),
    )
    return value


def array_bytes(values):
    stream = io.BytesIO()
    np.save(stream, np.asarray(values, dtype="<f4"), allow_pickle=False)
    return stream.getvalue()


def document_frame(documents):
    require({"text_sha", "text"} <= set(documents), "DOCUMENT_COLUMNS_MISSING")
    result = documents[["text_sha", "text"]].copy().reset_index(drop=True)
    require(not result.text_sha.duplicated().any(), "DOCUMENT_SHA_AMBIGUOUS")
    require(
        result.text.map(lambda x: isinstance(x, str) and bool(x.strip())).all(),
        "NONEMPTY_DOCUMENT_REQUIRED",
    )
    require(
        result.text_sha.map(
            lambda x: isinstance(x, str) and SHA.fullmatch(x) is not None
        ).all()
        and (result.text.map(text_sha) == result.text_sha).all(),
        "DOCUMENT_BYTES_CHANGED",
    )
    return result.sort_values("text_sha").reset_index(drop=True)


def _fingerprint(path):
    p = regular(path)
    s = p.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def encoder_identity(*, model_root=None):
    """Hash actual local model weights, not a movable model tag alone."""
    base = Path(model_root or Path.home() / ".ollama/models").absolute()
    manifest = regular(
        base / "manifests/registry.ollama.ai/library/embeddinggemma/latest"
    )
    value = read(manifest)
    require(
        value.get("schemaVersion") == 2 and isinstance(value.get("layers"), list),
        "LOCAL_ENCODER_MANIFEST_INVALID",
    )
    paths, sizes, media = {}, {}, {}
    for layer in [value["config"], *value["layers"]]:
        encoded = layer.get("digest", "")
        require(
            encoded.startswith("sha256:") and SHA.fullmatch(encoded[7:]) is not None,
            "LOCAL_ENCODER_BLOB_DIGEST_INVALID",
        )
        p = regular(base / "blobs" / ("sha256-" + encoded[7:]))
        require(
            p.stat().st_size == layer["size"] and file_sha(p) == encoded[7:],
            "LOCAL_ENCODER_BLOB_CHANGED",
        )
        paths[str(p)], sizes[str(p)], media[str(p)] = (
            encoded[7:],
            layer["size"],
            layer["mediaType"],
        )
    require(
        any("image.model" in x and sizes[p] > 100_000_000 for p, x in media.items()),
        "LOCAL_GGUF_ENCODER_REQUIRED",
    )
    return {
        "model": MODEL,
        "model_digest": file_sha(manifest),
        "manifest_path": str(manifest),
        "blob_hashes": paths,
        "blob_sizes": sizes,
        "fingerprints": {p: _fingerprint(p) for p in paths},
        "endpoint": ENDPOINT,
        "dimensions": EMBEDDING_DIM,
    }


def verify_encoder(identity, *, full=False):
    require(
        identity["model"] == MODEL
        and identity["endpoint"] == ENDPOINT
        and identity["dimensions"] == EMBEDDING_DIM,
        "ENCODER_IDENTITY_CHANGED",
    )
    require(
        file_sha(identity["manifest_path"]) == identity["model_digest"],
        "LOCAL_ENCODER_TAG_MOVED",
    )
    for path, expected in identity["blob_hashes"].items():
        require(
            _fingerprint(path) == identity["fingerprints"][path],
            "LOCAL_ENCODER_FILE_MOVED",
        )
        if full:
            require(file_sha(path) == expected, "LOCAL_ENCODER_BLOB_CHANGED")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise TransformRefused("LOCAL_ENCODER_REDIRECT_FORBIDDEN")


class LocalEncoder:
    """Literal loopback endpoints only; no proxy, cloud fallback, pull or retry."""

    def __init__(self):
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect()
        )
        self.requests = 0

    def request(self, path, payload=None):
        require(
            path in {"/api/tags", "/api/show", "/api/embed"},
            "ENCODER_ROUTE_NOT_ALLOWED",
        )
        raw = (
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False).encode()
        )
        request = urllib.request.Request(
            ENDPOINT + path, data=raw, headers={"Content-Type": "application/json"}
        )
        self.requests += 1
        try:
            with self.opener.open(request, timeout=120) as response:
                require(
                    response.status == 200 and response.url == ENDPOINT + path,
                    "LOCAL_ENCODER_RESPONSE_ENDPOINT_CHANGED",
                )
                result = json.load(response)
        except TransformRefused:
            raise
        except Exception:
            raise TransformRefused("LOCAL_ENCODER_REQUEST_UNCONFIRMED") from None
        require(isinstance(result, dict), "LOCAL_ENCODER_RESPONSE_INVALID")
        return result


def _server_pin(client, identity):
    tags = client.request("/api/tags")
    matches = [x for x in tags.get("models", []) if x.get("name") == MODEL]
    require(
        len(matches) == 1 and matches[0].get("digest") == identity["model_digest"],
        "LOCAL_SERVER_ENCODER_DIFFERS",
    )


def _vectors(client, identity, texts):
    verify_encoder(identity)
    _server_pin(client, identity)
    response = client.request(
        "/api/embed",
        {
            "model": MODEL,
            "input": list(texts),
            "truncate": False,
            "keep_alive": "5m",
            "options": {"num_ctx": 2048, "seed": RANDOM_STATE},
        },
    )
    verify_encoder(identity)
    _server_pin(client, identity)
    require(response.get("model") == MODEL, "ENCODER_RETURNED_MODEL_DIFFERS")
    values = np.asarray(response.get("embeddings"), dtype="<f4")
    require(
        values.shape == (len(texts), EMBEDDING_DIM)
        and np.isfinite(values).all()
        and (np.linalg.norm(values, axis=1) > 0).all(),
        "ENCODER_VECTOR_PROFILE_INVALID",
    )
    return values, {
        k: response.get(k)
        for k in ("total_duration", "load_duration", "prompt_eval_count")
    }


def prepare_embeddings(
    documents, out, *, client=None, batch_size=64, max_seconds=7200, identity=None
):
    """One immutable batch request per text set; unknown sends block automatic repetition."""
    require(
        type(batch_size) is int and 1 <= batch_size <= 128,
        "EMBEDDING_BATCH_SIZE_INVALID",
    )
    docs = document_frame(documents)
    out = output(Path(out).absolute() / "placeholder").parent
    identity = encoder_identity() if identity is None else identity
    verify_encoder(identity, full=True)
    client = LocalEncoder() if client is None else client
    _server_pin(client, identity)
    started = time.monotonic()
    metadata_path = out / "encoder.json"
    context = {
        "recipe": RECIPE["E32"],
        "encoder": identity,
        "documents_sha": digest(docs.to_dict("records")),
        "documents": len(docs),
        "batch_size": batch_size,
        "source_code_sha": file_sha(__file__),
    }
    if metadata_path.exists():
        old = sealed(read(metadata_path), "context_sha")
        require(
            all(old.get(k) == v for k, v in context.items()),
            "EMBEDDING_CACHE_CONTEXT_CHANGED",
        )
    else:
        write(metadata_path, context, "context_sha")
    batches, arrays = [], []
    inference_total = 0.0
    for ordinal, begin in enumerate(range(0, len(docs), batch_size), 1):
        require(
            time.monotonic() - started <= max_seconds, "EMBEDDING_TIME_BUDGET_EXHAUSTED"
        )
        block = docs.iloc[begin : begin + batch_size]
        folder = out / f"batches/{ordinal:06d}"
        receipt_path, array_path = folder / "receipt.json", folder / "vectors.npy"
        batch = {
            "ordinal": ordinal,
            "text_shas": block.text_sha.tolist(),
            "encoder_digest": identity["model_digest"],
            "context_file_sha": file_sha(metadata_path),
        }
        if receipt_path.exists():
            receipt = sealed(read(receipt_path), "receipt_sha")
            require(
                all(receipt.get(k) == v for k, v in batch.items())
                and file_sha(array_path) == receipt["vectors_file_sha"],
                "EMBEDDING_BATCH_CHANGED",
            )
            values = np.load(regular(array_path), allow_pickle=False)
        else:
            require(
                not (folder / "start.json").exists(),
                "EMBEDDING_SEND_REQUIRES_RECONCILIATION",
            )
            write(
                folder / "start.json",
                {
                    **batch,
                    "status": "STARTED",
                    "requested_at": dt.datetime.now(dt.UTC).isoformat(),
                },
                "start_sha",
            )
            inference_started = time.monotonic()
            values, timing = _vectors(client, identity, block.text.tolist())
            inference_seconds = time.monotonic() - inference_started
            write_bytes(array_path, array_bytes(values))
            receipt = write(
                receipt_path,
                {
                    **batch,
                    "status": "EMBEDDED",
                    "inference_seconds": inference_seconds,
                    "timing": timing,
                    "vectors_file_sha": file_sha(array_path),
                    "vector_shas": [
                        hashlib.sha256(v.tobytes()).hexdigest() for v in values
                    ],
                    "completed_at": dt.datetime.now(dt.UTC).isoformat(),
                },
                "receipt_sha",
            )
        require(
            values.dtype == np.dtype("float32")
            and values.shape == (len(block), EMBEDDING_DIM)
            and np.isfinite(values).all(),
            "EMBEDDING_CACHED_ARRAY_INVALID",
        )
        require(
            receipt["vector_shas"]
            == [hashlib.sha256(v.tobytes()).hexdigest() for v in values],
            "EMBEDDING_CACHED_VECTOR_CHANGED",
        )
        inference_total += receipt["inference_seconds"]
        require(
            inference_total <= max_seconds, "EMBEDDING_INFERENCE_TOTAL_BUDGET_EXHAUSTED"
        )
        batches.append(
            {
                "path": str(receipt_path),
                "file_sha": file_sha(receipt_path),
                "receipt_sha": receipt["receipt_sha"],
            }
        )
        arrays.append(values)
    values = (
        np.concatenate(arrays) if arrays else np.empty((0, EMBEDDING_DIM), dtype="<f4")
    )
    combined = out / "embeddings.npy"
    if combined.exists():
        require(
            np.array_equal(np.load(regular(combined), allow_pickle=False), values),
            "EMBEDDING_COMBINED_ARRAY_CHANGED",
        )
    else:
        write_bytes(combined, array_bytes(values))
    verify_encoder(identity, full=True)
    require(
        time.monotonic() - started <= max_seconds, "EMBEDDING_TIME_BUDGET_EXHAUSTED"
    )
    require(
        file_sha(__file__) == context["source_code_sha"], "EMBEDDING_SOURCE_CHANGED"
    )
    result = {
        "status": "LOCAL_EMBEDDINGS_COMPLETE",
        **context,
        "text_shas": docs.text_sha.tolist(),
        "array_path": str(combined),
        "array_file_sha": file_sha(combined),
        "batches": batches,
        "elapsed_seconds": time.monotonic() - started,
        "external_HTTP": 0,
        "local_HTTP_requests": client.requests,
        "encoder_fits": 0,
        "inference_seconds": inference_total,
    }
    manifest = out / "manifest.json"
    if manifest.exists():
        previous = sealed(read(manifest), "manifest_sha")
        require(
            previous["array_file_sha"] == result["array_file_sha"]
            and previous["context_file_sha"] == file_sha(metadata_path),
            "EMBEDDING_FINAL_MANIFEST_CHANGED",
        )
        return previous
    return write(
        manifest,
        {**result, "context_file_sha": file_sha(metadata_path)},
        "manifest_sha",
    )


def load_embeddings(metadata, documents):
    info = (
        sealed(read(metadata), "manifest_sha")
        if isinstance(metadata, (str, Path))
        else metadata
    )
    sealed(info, "manifest_sha")
    docs = document_frame(documents)
    require(
        info["status"] == "LOCAL_EMBEDDINGS_COMPLETE"
        and info["text_shas"] == docs.text_sha.tolist()
        and info["documents_sha"] == digest(docs.to_dict("records"))
        and file_sha(info["array_path"]) == info["array_file_sha"],
        "EMBEDDINGS_CONTEXT_CHANGED",
    )
    for batch in info["batches"]:
        require(
            file_sha(batch["path"]) == batch["file_sha"],
            "EMBEDDINGS_BATCH_RECEIPT_CHANGED",
        )
    values = np.load(regular(info["array_path"]), allow_pickle=False)
    require(
        values.shape == (len(docs), EMBEDDING_DIM) and np.isfinite(values).all(),
        "EMBEDDINGS_ARRAY_PROFILE_CHANGED",
    )
    return values, info


def vectorizer(method):
    if method == "H32":
        return HashingVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            n_features=2**16,
            alternate_sign=True,
            norm="l2",
            lowercase=False,
            dtype=np.float32,
        )
    require(method == "T32", "TEXT_VECTORIZER_METHOD_INVALID")
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        max_features=16384,
        min_df=3,
        sublinear_tf=True,
        norm="l2",
        lowercase=False,
        dtype=np.float32,
    )


@contextmanager
def fit_limit(seconds=600):
    def timeout(_signal, _frame):
        raise TransformRefused("TRANSFORM_TIME_BUDGET_EXHAUSTED")

    previous = signal.getsignal(signal.SIGALRM)
    require(
        signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0),
        "TRANSFORM_TIMER_ALREADY_ACTIVE",
    )
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _peak_rss():
    # This project executes on Darwin, whose ru_maxrss unit is bytes.
    import sys

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def _dataset(path):
    manifest = sealed(read(path), "manifest_sha")
    require(manifest["status"] == "DATA_READY", "TEXT_DATASET_NOT_READY")
    for name in ("dataset", "documents"):
        require(
            file_sha(manifest[name]["path"]) == manifest[name]["file_sha"],
            "TEXT_DATASET_INPUT_CHANGED",
        )
    rows = pd.read_parquet(manifest["dataset"]["path"])
    documents = document_frame(pd.read_parquet(manifest["documents"]["path"]))
    require(
        set(KEYS + (TEXT_SHA,)) <= set(rows) and not rows.duplicated(list(KEYS)).any(),
        "TEXT_DATASET_KEYS_INVALID",
    )
    require(set(rows[TEXT_SHA].dropna()) <= set(documents.text_sha), "UNKNOWN_TEXT_SHA")
    return rows, documents, manifest


def _fit_transform(method, train_docs, all_docs, embeddings):
    estimator = vectorizer(method) if method != "E32" else None
    if method == "E32":
        matrix, target = embeddings[0], embeddings[1]
    else:
        matrix = estimator.fit_transform(train_docs)
        target = estimator.transform(all_docs)
    require(min(matrix.shape) >= DIMENSIONS, "TRANSFORM_TRAIN_CORPUS_TOO_SMALL")
    svd = TruncatedSVD(
        n_components=DIMENSIONS,
        algorithm="randomized",
        n_iter=5,
        random_state=RANDOM_STATE,
    )
    svd.fit(matrix)
    values = np.asarray(svd.transform(target), dtype="<f4")
    require(
        values.shape == (len(all_docs), DIMENSIONS) and np.isfinite(values).all(),
        "TEXT_PROJECTION_INVALID",
    )
    return {"vectorizer": estimator, "svd": svd}, values


def _fit_year(
    dataset_manifest_path, year, out, embeddings_manifest, *, methods=METHODS
):
    """Fit each requested projection once, using only unique eligible training texts."""
    require(type(year) is int and 2021 <= year <= 2026, "TRANSFORM_YEAR_INVALID")
    require(
        methods and len(set(methods)) == len(methods) and set(methods) <= set(METHODS),
        "TRANSFORM_METHODS_INVALID",
    )
    rows, docs, dataset = _dataset(dataset_manifest_path)
    dates = pd.to_datetime(rows.race_date)
    eligible = _eligible(rows)
    train = eligible.loc[pd.to_datetime(eligible.race_date).dt.year.lt(year)]
    train_shas = sorted(set(train[TEXT_SHA].dropna()))
    require(len(train_shas) >= DIMENSIONS, "TRANSFORM_TRAIN_DOCUMENTS_INSUFFICIENT")
    indexes = pd.Index(docs.text_sha)
    locations = indexes.get_indexer(train_shas)
    require(
        (locations >= 0).all() and dates.dt.year.between(2007, 2026).all(),
        "TRANSFORM_TRAIN_PARTITION_INVALID",
    )
    code = file_sha(__file__)
    context = {
        "schema_version": "jrdb-text-probe189-year-v1",
        "year": year,
        "dataset_manifest_path": str(regular(dataset_manifest_path)),
        "dataset_manifest_file_sha": file_sha(dataset_manifest_path),
        "dataset_file_sha": dataset["dataset"]["file_sha"],
        "documents_file_sha": dataset["documents"]["file_sha"],
        "source_code_sha": code,
        "recipe": RECIPE,
        "sklearn": sklearn.__version__,
        "training_cutoff": f"{year - 1}-12-31",
        "training_rows": len(train),
        "training_unique_texts": len(train_shas),
        "training_text_shas": train_shas,
        "all_text_shas": docs.text_sha.tolist(),
    }
    out = output(Path(out).absolute() / "placeholder").parent
    embedding_values, embedding_info = (
        load_embeddings(embeddings_manifest, docs) if "E32" in methods else (None, None)
    )
    parts, material = [], {}
    for method in methods:
        folder = out / method
        receipt_path = folder / "receipt.json"
        if receipt_path.exists():
            receipt = sealed(read(receipt_path), "receipt_sha")
            require(
                all(receipt.get(k) == v for k, v in context.items())
                and receipt["method"] == method,
                "TRANSFORM_EXISTING_CONTEXT_CHANGED",
            )
            for key in ("estimator", "projections"):
                require(
                    file_sha(receipt[key + "_path"]) == receipt[key + "_file_sha"],
                    "TRANSFORM_ARTIFACT_CHANGED",
                )
            projected = np.load(
                regular(receipt["projections_path"]), allow_pickle=False
            )
        else:
            require(
                not (folder / "start.json").exists(),
                "TRANSFORM_START_REQUIRES_RECONCILIATION",
            )
            ledger_start = _admit_fit(year, method)
            write(
                folder / "start.json",
                {
                    **context,
                    "method": method,
                    "status": "TRANSFORM_STARTED",
                    "started_at": dt.datetime.now(dt.UTC).isoformat(),
                },
                "start_sha",
            )
            started = time.monotonic()
            try:
                with fit_limit():
                    estimator, projected = _fit_transform(
                        method,
                        docs.iloc[locations].text.tolist(),
                        docs.text.tolist(),
                        (embedding_values[locations], embedding_values)
                        if method == "E32"
                        else None,
                    )
                    require(
                        _peak_rss() <= RECIPE["maximum_rss_bytes"],
                        "TRANSFORM_RSS_BUDGET_EXCEEDED",
                    )
                    estimator_path = folder / "estimator.joblib"
                    stream = io.BytesIO()
                    joblib.dump(estimator, stream, compress=0)
                    write_bytes(estimator_path, stream.getvalue())
                    projection_path = write_bytes(
                        folder / "document-projections.npy", array_bytes(projected)
                    )
                    # Round-trip replay is included before a transformer is reusable.
                    loaded = joblib.load(regular(estimator_path))
                    replay = _apply(
                        loaded, method, docs.text.tolist(), embedding_values
                    )
                    require(
                        np.array_equal(replay, projected),
                        "TRANSFORM_SERIALIZATION_REPLAY_DIFFERS",
                    )
                    receipt = write(
                        receipt_path,
                        {
                            **context,
                            "status": "TRANSFORM_COMPLETED",
                            "method": method,
                            "fit_seconds": time.monotonic() - started,
                            "peak_rss_bytes": _peak_rss(),
                            "new_transformer_fits": 1,
                            "estimator_path": str(estimator_path),
                            "estimator_file_sha": file_sha(estimator_path),
                            "projections_path": str(projection_path),
                            "projections_file_sha": file_sha(projection_path),
                            "embedding_manifest_sha": embedding_info["manifest_sha"]
                            if embedding_info
                            else None,
                            "train_only": True,
                            "target_labels_used": False,
                        },
                        "receipt_sha",
                    )
            except BaseException as error:
                _finish_fit(
                    ledger_start,
                    "FAILED",
                    time.monotonic() - started,
                    type(error).__name__,
                )
                raise
            _finish_fit(ledger_start, "COMPLETED", receipt["fit_seconds"])
        require(
            projected.shape == (len(docs), DIMENSIONS) and np.isfinite(projected).all(),
            "TRANSFORM_CACHED_PROJECTION_INVALID",
        )
        parts.append(receipt)
        material[method] = projected
    keys = rows[list(KEYS)].copy()
    key_sha = key_order_sha(keys)
    key_path = out / "keys.parquet"
    if key_path.exists():
        require(
            pd.read_parquet(regular(key_path)).equals(keys),
            "TRANSFORM_FEATURE_KEYS_CHANGED",
        )
    else:
        stream = io.BytesIO()
        keys.to_parquet(stream, index=False)
        write_bytes(key_path, stream.getvalue())
    mapping = indexes.get_indexer(rows[TEXT_SHA])
    available = mapping >= 0
    files = {}
    for method in methods:
        values = np.full((len(rows), DIMENSIONS), np.nan, dtype=np.float32)
        values[available] = material[method][mapping[available]]
        path = out / f"{method}-rows.npy"
        if path.exists():
            require(
                np.array_equal(
                    np.load(regular(path), allow_pickle=False), values, equal_nan=True
                ),
                "TRANSFORM_FEATURE_ROWS_CHANGED",
            )
        else:
            write_bytes(path, array_bytes(values))
        files[method] = {
            "path": str(path),
            "file_sha": file_sha(path),
            "columns": list(COLUMNS[method]),
            "rows": len(rows),
            "key_order_sha": key_sha,
        }
    require(
        file_sha(__file__) == code
        and file_sha(dataset_manifest_path) == context["dataset_manifest_file_sha"],
        "TRANSFORM_INPUT_CHANGED_DURING_FIT",
    )
    result = {
        **context,
        "status": "YEAR_TEXT_TRANSFORMS_READY",
        "methods": list(methods),
        "files": files,
        "keys": {
            "path": str(key_path),
            "file_sha": file_sha(key_path),
            "rows": len(rows),
            "key_order_sha": key_sha,
        },
        "numeric": {m: list(COLUMNS[m]) for m in methods},
        "embedding_manifest_path": str(regular(embeddings_manifest))
        if embedding_info
        else None,
        "embedding_manifest_file_sha": file_sha(embeddings_manifest)
        if embedding_info
        else None,
        "encoder": embedding_info["encoder"] if embedding_info else None,
        "receipts": {
            p["method"]: {
                "path": str(out / p["method"] / "receipt.json"),
                "file_sha": file_sha(out / p["method"] / "receipt.json"),
                "receipt_sha": p["receipt_sha"],
            }
            for p in parts
        },
        "external_HTTP": 0,
        "LightGBM_fits": 0,
    }
    path = out / ("manifest-" + "-".join(methods) + ".json")
    if path.exists():
        previous = sealed(read(path), "manifest_sha")
        require(
            all(previous.get(k) == v for k, v in result.items()),
            "YEAR_TRANSFORM_MANIFEST_CHANGED",
        )
        return previous
    return write(path, result, "manifest_sha")


def key_order_sha(keys):
    """Bind order, exact key types and values using canonical pandas JSON serialization."""
    return digest(
        {
            "columns": list(KEYS),
            "dtypes": [str(keys[c].dtype) for c in KEYS],
            "rows": keys[list(KEYS)].to_json(orient="values", date_format="iso"),
        }
    )


def _ledger_root():
    return ROOT / "artifacts/jrdb-text-probe189/cache/transformers/fit-ledger"


def _admit_fit(year, method):
    root = _ledger_root()
    records = [sealed(read(p), "start_sha") for p in root.glob("*/start.json")]
    require(len(records) < 18, "TRANSFORM_TOTAL_FIT_BUDGET_EXHAUSTED")
    elapsed = 0.0
    for record in records:
        end = root / record["job"] / "end.json"
        require(end.exists(), "TRANSFORM_UNFINISHED_FIT_REQUIRES_RECONCILIATION")
        result = sealed(read(end), "end_sha")
        require(
            result["status"] == "COMPLETED",
            "TRANSFORM_FAILED_FIT_REQUIRES_RECONCILIATION",
        )
        elapsed += result["elapsed_seconds"]
    require(elapsed + 600 <= 7200, "TRANSFORM_TOTAL_TIME_BUDGET_EXHAUSTED")
    job = f"{year}-{method}"
    require(not (root / job / "start.json").exists(), "TRANSFORM_JOB_ALREADY_STARTED")
    value = write(
        root / job / "start.json",
        {
            "job": job,
            "year": year,
            "method": method,
            "status": "STARTED",
            "reserved_seconds": 600,
            "started_at": dt.datetime.now(dt.UTC).isoformat(),
        },
        "start_sha",
    )
    return value


def _finish_fit(start, status, elapsed, error_type=None):
    write(
        _ledger_root() / start["job"] / "end.json",
        {
            "job": start["job"],
            "start_sha": start["start_sha"],
            "status": status,
            "elapsed_seconds": elapsed,
            "error_type": error_type,
            "ended_at": dt.datetime.now(dt.UTC).isoformat(),
        },
        "end_sha",
    )


def fit_year(dataset_manifest_path, year, out, embeddings_manifest, *, methods=METHODS):
    """One serial immutable fit per year/method, with a separate eighteen-fit ledger."""
    lock_path = output(_ledger_root() / "serial.lock")
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return _fit_year(
                dataset_manifest_path, year, out, embeddings_manifest, methods=methods
            )
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load_year(manifestpath, *, expected_file_sha, dataset_manifest_path):
    """Read-only SHA-bound row matrices; no fitting, HTTP or weight rehashing."""
    require(
        file_sha(manifestpath) == expected_file_sha, "YEAR_TRANSFORM_MANIFEST_CHANGED"
    )
    info = sealed(read(manifestpath), "manifest_sha")
    require(
        info["status"] == "YEAR_TEXT_TRANSFORMS_READY"
        and info["recipe"] == RECIPE
        and info["source_code_sha"] == file_sha(__file__)
        and str(regular(dataset_manifest_path)) == info["dataset_manifest_path"]
        and file_sha(dataset_manifest_path) == info["dataset_manifest_file_sha"],
        "YEAR_TRANSFORM_CONTEXT_CHANGED",
    )
    rows, docs, _ = _dataset(dataset_manifest_path)
    key = info["keys"]
    require(
        file_sha(key["path"]) == key["file_sha"]
        and pd.read_parquet(regular(key["path"])).equals(rows[list(KEYS)])
        and key_order_sha(rows[list(KEYS)]) == key["key_order_sha"],
        "TRANSFORM_KEY_ORDER_CHANGED",
    )
    require(
        docs.text_sha.tolist() == info["all_text_shas"],
        "TRANSFORM_DOCUMENT_ORDER_CHANGED",
    )
    if info["encoder"] is not None:
        verify_encoder(info["encoder"])
        require(
            file_sha(info["embedding_manifest_path"])
            == info["embedding_manifest_file_sha"],
            "EMBEDDINGS_MANIFEST_CHANGED",
        )
    result = {}
    missing = rows[TEXT_SHA].isna().to_numpy()
    for method in info["methods"]:
        ref, block = info["receipts"][method], info["files"][method]
        require(file_sha(ref["path"]) == ref["file_sha"], "TRANSFORM_RECEIPT_CHANGED")
        receipt = sealed(read(ref["path"]), "receipt_sha")
        require(
            receipt["source_code_sha"] == info["source_code_sha"]
            and receipt["training_text_shas"] == info["training_text_shas"]
            and receipt["method"] == method
            and receipt["recipe"] == RECIPE
            and receipt["status"] == "TRANSFORM_COMPLETED",
            "TRANSFORM_RECEIPT_CONTEXT_CHANGED",
        )
        for name in ("estimator", "projections"):
            require(
                file_sha(receipt[name + "_path"]) == receipt[name + "_file_sha"],
                "TRANSFORM_ARTIFACT_CHANGED",
            )
        require(
            block["columns"] == list(COLUMNS[method])
            and block["rows"] == len(rows)
            and block["key_order_sha"] == key["key_order_sha"]
            and file_sha(block["path"]) == block["file_sha"],
            "TRANSFORM_MATRIX_CHANGED",
        )
        values = np.load(regular(block["path"]), mmap_mode="r", allow_pickle=False)
        require(
            values.dtype == np.dtype("float32")
            and values.shape == (len(rows), DIMENSIONS)
            and np.isnan(values[missing]).all()
            and np.isfinite(values[~missing]).all(),
            "TRANSFORM_MATRIX_PROFILE_CHANGED",
        )
        result[method] = values
    return result


def _apply(estimator, method, texts, embeddings):
    with threadpool_limits(limits=1):
        matrix = (
            embeddings if method == "E32" else estimator["vectorizer"].transform(texts)
        )
        return np.asarray(estimator["svd"].transform(matrix), dtype="<f4")


def replay_year(metadata, embeddings_manifest):
    """Read-only complete projection replay; only trusted SHA-pinned own estimators load."""
    info = (
        sealed(read(metadata), "manifest_sha")
        if isinstance(metadata, (str, Path))
        else metadata
    )
    sealed(info, "manifest_sha")
    require(
        info["source_code_sha"] == file_sha(__file__) and info["recipe"] == RECIPE,
        "TRANSFORM_REPLAY_SOURCE_CHANGED",
    )
    rows, docs, _ = _dataset(info["dataset_manifest_path"])
    require(
        file_sha(info["dataset_manifest_path"]) == info["dataset_manifest_file_sha"]
        and docs.text_sha.tolist() == info["all_text_shas"],
        "TRANSFORM_REPLAY_DATA_CHANGED",
    )
    embeddings, _e = (
        load_embeddings(embeddings_manifest, docs)
        if "E32" in info["methods"]
        else (None, None)
    )
    manifest_path = metadata if isinstance(metadata, (str, Path)) else None
    require(manifest_path is not None, "REPLAY_MANIFEST_PATH_REQUIRED")
    expected = load_year(
        manifest_path,
        expected_file_sha=file_sha(manifest_path),
        dataset_manifest_path=info["dataset_manifest_path"],
    )
    positions = pd.Index(docs.text_sha).get_indexer(rows[TEXT_SHA])
    available = positions >= 0
    maximum = 0.0
    for method in info["methods"]:
        ref = info["receipts"][method]
        require(
            file_sha(ref["path"]) == ref["file_sha"], "TRANSFORM_REPLAY_RECEIPT_CHANGED"
        )
        receipt = sealed(read(ref["path"]), "receipt_sha")
        require(
            receipt["recipe"] == RECIPE
            and receipt["source_code_sha"] == info["source_code_sha"],
            "TRANSFORM_REPLAY_CONTEXT_CHANGED",
        )
        require(
            file_sha(receipt["estimator_path"]) == receipt["estimator_file_sha"],
            "TRANSFORM_REPLAY_ESTIMATOR_CHANGED",
        )
        estimator = joblib.load(regular(receipt["estimator_path"]))
        values = _apply(estimator, method, docs.text.tolist(), embeddings)
        require(
            file_sha(receipt["projections_path"]) == receipt["projections_file_sha"],
            "TRANSFORM_REPLAY_ARRAY_CHANGED",
        )
        require(
            np.array_equal(
                values,
                np.load(regular(receipt["projections_path"]), allow_pickle=False),
            ),
            "TRANSFORM_DOCUMENT_REPLAY_DIFFERS",
        )
        actual = expected[method]
        require(
            np.isnan(actual[~available]).all() and np.isfinite(actual[available]).all(),
            "TRANSFORM_MISSINGNESS_CHANGED",
        )
        delta = (
            np.max(np.abs(actual[available] - values[positions[available]]))
            if available.any()
            else 0.0
        )
        maximum = max(maximum, float(delta))
        require(delta == 0, "TRANSFORM_ROW_REPLAY_DIFFERS")
    return {
        "status": "TEXT_TRANSFORM_REPLAY_PASS",
        "maximum_abs_diff": maximum,
        "rows": len(rows),
        "methods": info["methods"],
        "external_HTTP": 0,
        "new_transformer_fits": 0,
        "LightGBM_fits": 0,
    }


def probe_encoder(out, *, client=None, identity=None):
    texts = [
        "先行勢が粘る展開。",
        "差し馬が有利な流れ。",
        "馬場の有利不利は目立たない。",
    ]
    docs = pd.DataFrame({"text_sha": [text_sha(t) for t in texts], "text": texts})
    return prepare_embeddings(
        docs, out, client=client, identity=identity, batch_size=3, max_seconds=180
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "probe":
        result = probe_encoder(args.out)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "documents": result["documents"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "external_HTTP": 0,
                }
            )
        )


if __name__ == "__main__":
    main()
