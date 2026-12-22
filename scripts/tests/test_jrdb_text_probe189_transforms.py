"""Local synthetic checks; no original commentary, Ollama or predictive fitting."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_text_probe189 import transforms as T


@pytest.fixture
def scope(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path)
    return tmp_path / "artifacts/jrdb-text-probe189"


def identity(tmp_path):
    manifest = tmp_path / "model.json"
    blob = tmp_path / "weights.gguf"
    manifest.write_bytes(b"immutable synthetic model manifest")
    blob.write_bytes(b"immutable synthetic weights")
    return {
        "model": T.MODEL,
        "endpoint": T.ENDPOINT,
        "dimensions": T.EMBEDDING_DIM,
        "model_digest": T.file_sha(manifest),
        "manifest_path": str(manifest),
        "blob_hashes": {str(blob): T.file_sha(blob)},
        "blob_sizes": {str(blob): blob.stat().st_size},
        "fingerprints": {str(blob): T._fingerprint(blob)},
    }


class FakeEncoder:
    def __init__(self, pin):
        self.pin = pin
        self.requests = 0
        self.calls = []

    def request(self, path, payload=None):
        self.requests += 1
        self.calls.append((path, payload))
        if path == "/api/tags":
            return {"models": [{"name": T.MODEL, "digest": self.pin["model_digest"]}]}
        assert path == "/api/embed"
        assert payload["truncate"] is False and payload["model"] == T.MODEL
        values = [
            np.random.default_rng(int(T.text_sha(t)[:8], 16)).normal(size=768).tolist()
            for t in payload["input"]
        ]
        return {
            "model": T.MODEL,
            "embeddings": values,
            "total_duration": 100,
            "load_duration": 10,
            "prompt_eval_count": 5,
        }


def documents(texts):
    return pd.DataFrame({"text_sha": [T.text_sha(t) for t in texts], "text": texts})


def test_document_content_bound():
    docs = documents(["先行", "差し"])
    assert len(T.document_frame(docs)) == 2
    with pytest.raises(T.TransformRefused, match="DOCUMENT_BYTES_CHANGED"):
        T.document_frame(docs.assign(text="違う本文"))
    with pytest.raises(T.TransformRefused, match="AMBIGUOUS"):
        T.document_frame(pd.concat([docs, docs]))
    with pytest.raises(T.TransformRefused, match="NONEMPTY"):
        T.document_frame(documents([" "]))


def test_fake_encoder_cache_and_resume(scope, tmp_path):
    pin = identity(tmp_path)
    client = FakeEncoder(pin)
    docs = documents(["先行", "差し", "追込"])
    result = T.prepare_embeddings(
        docs, scope / "fake-cache", client=client, identity=pin, batch_size=2
    )
    assert sum(c[0] == "/api/embed" for c in client.calls) == 2
    values, _ = T.load_embeddings(scope / "fake-cache/manifest.json", docs)
    assert values.shape == (3, 768)
    second = FakeEncoder(pin)
    replay = T.prepare_embeddings(
        docs, scope / "fake-cache", client=second, identity=pin, batch_size=2
    )
    assert result == replay
    assert not any(c[0] == "/api/embed" for c in second.calls)
    assert result["external_HTTP"] == 0 and result["encoder_fits"] == 0


def test_unknown_send_is_never_repeated(scope, tmp_path):
    pin = identity(tmp_path)

    class Failed(FakeEncoder):
        def request(self, path, payload=None):
            if path == "/api/embed":
                raise T.TransformRefused("UNCONFIRMED")
            return super().request(path, payload)

    docs = documents(["先行"])
    with pytest.raises(T.TransformRefused, match="UNCONFIRMED"):
        T.prepare_embeddings(docs, scope / "unknown", client=Failed(pin), identity=pin)
    second = FakeEncoder(pin)
    with pytest.raises(T.TransformRefused, match="RECONCILIATION"):
        T.prepare_embeddings(docs, scope / "unknown", client=second, identity=pin)
    assert not any(c[0] == "/api/embed" for c in second.calls)


def test_tag_move_bad_vector_and_redirect_refused(scope, tmp_path):
    pin = identity(tmp_path)
    bad = FakeEncoder(pin)
    bad.pin = {**pin, "model_digest": "0" * 64}
    with pytest.raises(T.TransformRefused, match="SERVER_ENCODER_DIFFERS"):
        T.prepare_embeddings(
            documents(["先行"]), scope / "tag", client=bad, identity=pin
        )

    class Wrong(FakeEncoder):
        def request(self, path, payload=None):
            if path == "/api/embed":
                return {"model": T.MODEL, "embeddings": [[float("nan")] * 768]}
            return super().request(path, payload)

    with pytest.raises(T.TransformRefused, match="VECTOR_PROFILE"):
        T.prepare_embeddings(
            documents(["先行"]), scope / "bad", client=Wrong(pin), identity=pin
        )
    with pytest.raises(T.TransformRefused, match="REDIRECT_FORBIDDEN"):
        T._NoRedirect().redirect_request(
            None, None, 302, "", {}, "https://example.invalid"
        )
    blob = Path(next(iter(pin["blob_hashes"])))
    blob.write_bytes(b"changed")
    with pytest.raises(T.TransformRefused, match="FILE_MOVED"):
        T.verify_encoder(pin)


def dataset(scope):
    texts = [
        f"先行勢が粘り差し馬も伸びた展開。組{i:03d}展開位置{i % 7}末脚{i % 9}"
        for i in range(50)
    ]
    texts += [f"未来専用語ズヴヂ。隊列{i}先行展開" for i in range(6)]
    docs = T.document_frame(documents(texts))
    rows = []
    for i, text in enumerate([*texts, None]):
        for horse in (1, 2):
            rows.append(
                {
                    "race_id": f"race{i}",
                    "horse_id": f"horse{i}-{horse}",
                    "horse_number": horse,
                    "race_date": pd.Timestamp("2020-01-01" if i < 50 else "2021-01-01"),
                    T.TEXT_SHA: T.text_sha(text) if text else None,
                    "result_status": "finished",
                    "finish_order": horse,
                    "won": int(horse == 1),
                    "race_ok": True,
                    "field_size": 2,
                }
            )
    frame = pd.DataFrame(rows)
    info = {"status": "DATA_READY"}
    for key, value in (("dataset", frame), ("documents", docs)):
        path = T.output(scope / f"data/{key}.parquet")
        value.to_parquet(path, index=False)
        info[key] = {
            "path": str(path),
            "file_sha": T.file_sha(path),
            "rows": len(value),
        }
    path = scope / "data/manifest.json"
    T.write(path, info, "manifest_sha")
    return path, frame, docs


def test_train_only_fit_shared_replay_keys_and_tamper(scope, monkeypatch):
    path, rows, docs = dataset(scope)
    out = scope / "cache/transformers/year=2021"
    first = T.fit_year(path, 2021, out, None, methods=("H32", "T32"))
    manifest = out / "manifest-H32-T32.json"
    assert first["training_rows"] == 100 and first["training_unique_texts"] == 50
    expected = sorted(set(rows.loc[rows.race_date.dt.year.eq(2020), T.TEXT_SHA]))
    assert first["training_text_shas"] == expected
    receipt = T.read(first["receipts"]["T32"]["path"])
    fitted = joblib.load(receipt["estimator_path"])
    assert "ヴヂ" not in fitted["vectorizer"].vocabulary_
    blocks = T.load_year(
        manifest, expected_file_sha=T.file_sha(manifest), dataset_manifest_path=path
    )
    assert set(blocks) == {"H32", "T32"}
    assert blocks["H32"].shape == (114, 32)
    assert np.isnan(blocks["H32"][-2:]).all()
    assert T.replay_year(manifest, None)["maximum_abs_diff"] == 0
    monkeypatch.setattr(
        T, "_fit_transform", lambda *a: pytest.fail("a frozen transformer refitted")
    )
    assert T.fit_year(path, 2021, out, None, methods=("H32", "T32")) == first
    assert len(list(T._ledger_root().glob("*/start.json"))) == 2
    block = Path(first["files"]["H32"]["path"])
    with block.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(T.TransformRefused, match="MATRIX_CHANGED"):
        T.load_year(
            manifest, expected_file_sha=T.file_sha(manifest), dataset_manifest_path=path
        )


def test_ledger_blocks_failed_or_unfinished(scope):
    first = T._admit_fit(2021, "H32")
    with pytest.raises(T.TransformRefused, match="UNFINISHED"):
        T._admit_fit(2021, "T32")
    T._finish_fit(first, "FAILED", 1.0, "SyntheticFailure")
    with pytest.raises(T.TransformRefused, match="FAILED_FIT"):
        T._admit_fit(2021, "T32")


def test_no_proxy_and_literal_route():
    client = T.LocalEncoder()
    with pytest.raises(T.TransformRefused, match="ROUTE_NOT_ALLOWED"):
        client.request("https://example.invalid/api/embed", {})
    assert client.requests == 0
    proxies = [
        x
        for x in client.opener.handlers
        if isinstance(x, T.urllib.request.ProxyHandler)
    ]
    assert not proxies or all(not x.proxies for x in proxies)


def test_embedding_projection_frozen_and_replayed(scope, tmp_path, monkeypatch):
    path, rows, docs = dataset(scope)
    pin = identity(tmp_path)
    cache = scope / "embedding-cache"
    T.prepare_embeddings(
        docs, cache, client=FakeEncoder(pin), identity=pin, batch_size=64
    )
    out = scope / "cache/transformers/year=2021"
    info = T.fit_year(path, 2021, out, cache / "manifest.json", methods=("E32",))
    manifest = out / "manifest-E32.json"
    monkeypatch.setattr(
        T.LocalEncoder, "request", lambda *a, **k: pytest.fail("HTTP during replay")
    )
    assert T.replay_year(manifest, cache / "manifest.json")["maximum_abs_diff"] == 0
    assert info["encoder"]["model_digest"] == pin["model_digest"]
    loaded = T.load_year(
        manifest, expected_file_sha=T.file_sha(manifest), dataset_manifest_path=path
    )
    assert loaded["E32"].shape == (len(rows), 32)
    manifest_model = Path(pin["manifest_path"])
    manifest_model.write_bytes(b"moved tag")
    with pytest.raises(T.TransformRefused, match="TAG_MOVED"):
        T.load_year(
            manifest, expected_file_sha=T.file_sha(manifest), dataset_manifest_path=path
        )


def test_total_fit_and_time_caps(scope):
    for year in range(2021, 2027):
        for method in T.METHODS:
            T._finish_fit(T._admit_fit(year, method), "COMPLETED", 1.0)
    with pytest.raises(T.TransformRefused, match="TOTAL_FIT_BUDGET"):
        T._admit_fit(2027, "H32")


def test_total_transform_time_admission(scope):
    jobs = [(year, method) for year in range(2021, 2027) for method in T.METHODS]
    for year, method in jobs[:12]:
        T._finish_fit(T._admit_fit(year, method), "COMPLETED", 600.0)
    with pytest.raises(T.TransformRefused, match="TOTAL_TIME_BUDGET"):
        T._admit_fit(*jobs[12])


def test_partial_methods_then_combined_never_refit(scope, tmp_path, monkeypatch):
    path, _, docs = dataset(scope)
    pin = identity(tmp_path)
    cache = scope / "embedding-cache"
    T.prepare_embeddings(docs, cache, client=FakeEncoder(pin), identity=pin)
    out = scope / "cache/transformers/year=2021"
    T.fit_year(path, 2021, out, None, methods=("H32", "T32"))
    T.fit_year(path, 2021, out, cache / "manifest.json", methods=("E32",))
    monkeypatch.setattr(
        T, "_fit_transform", lambda *a: pytest.fail("a partial fit repeated")
    )
    combined = T.fit_year(path, 2021, out, cache / "manifest.json")
    assert set(combined["files"]) == set(T.METHODS)
    assert len(list(T._ledger_root().glob("*/start.json"))) == 3
    assert (
        T.replay_year(out / "manifest-H32-T32-E32.json", cache / "manifest.json")[
            "maximum_abs_diff"
        ]
        == 0
    )
