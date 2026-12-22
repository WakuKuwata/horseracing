"""Bounded provenance presence diagnostic. No PDF, outcome, or model access."""

import argparse
import ast
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qsl, unquote, urlsplit


ROOT = Path(__file__).resolve().parents[3]
KEYS = (
    "html_sha256", "raw_sha256", "page_sha256", "source_revision",
    "parser_revision", "complete_block", "complete_blocks", "payout_block",
    "payout_blocks", "block_state",
)
HASH_KEYS = KEYS[:5]
SOURCES = ("jra_official", "netkeiba", "umanity")
STATUSES = ("pending", "running", "completed", "failed", "success", "cancelled")
OPTIONS = "-c default_transaction_read_only=on -c statement_timeout=5000"
BEGIN = "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY"
CAP = 10000

# These two statements are fixed source, never printed or written to run logs.
Q1 = """
SELECT t.race_id, p.race_id IS NOT NULL AS present,
       CASE WHEN p.source=ANY(%s::text[]) THEN p.source ELSE 'unknown' END AS source,
       p.official_at,p.observed_at,p.ingestion_job_id,p.created_at,p.updated_at,
       current_setting('transaction_read_only') AS ro,
       current_setting('transaction_isolation') AS isolation,
       current_setting('statement_timeout') AS timeout,
       transaction_timestamp() AS snapshot_at
FROM unnest(%s::text[]) AS t(race_id)
LEFT JOIN race_field_provenance p
  ON p.race_id=t.race_id AND p.field_group=%s
ORDER BY t.race_id LIMIT %s
"""
Q2 = """
SELECT t.job_id, j.ingestion_job_id IS NOT NULL AS present,
       CASE WHEN j.source=ANY(%s::text[]) THEN j.source ELSE 'unknown' END AS source,
       CASE WHEN j.status=ANY(%s::text[]) THEN j.status ELSE 'unknown' END AS status,
       j.job_type IS NOT NULL AS job_type_present,
       j.started_at,j.completed_at,j.created_at,j.updated_at,
       jsonb_typeof(j.summary) AS summary_type,
       pg_column_size(j.summary) AS summary_bytes,
       (SELECT jsonb_agg(jsonb_build_object(
          'key',k,'present',CASE WHEN jsonb_typeof(j.summary)='object'
                              THEN COALESCE(j.summary ? k,false) ELSE false END,
          'type',CASE WHEN jsonb_typeof(j.summary)='object'
                      THEN jsonb_typeof(j.summary->k) ELSE NULL END,
          'hash',CASE WHEN jsonb_typeof(j.summary)='object' AND k=ANY(%s::text[])
                  AND jsonb_typeof(j.summary->k)='string'
                  AND (j.summary->>k) ~ '^[0-9A-Fa-f]{64}$'
                 THEN j.summary->>k ELSE NULL END,
          'complete',CASE WHEN jsonb_typeof(j.summary)='object'
                           AND jsonb_typeof(j.summary->k)='boolean'
                           THEN j.summary->>k
                         WHEN jsonb_typeof(j.summary)='object'
                           AND jsonb_typeof(j.summary->k)='string'
                           AND j.summary->>k='complete' THEN 'complete'
                         ELSE NULL END) ORDER BY k)
        FROM unnest(%s::text[]) AS keys(k)) AS key_metadata
FROM unnest(%s::uuid[]) AS t(job_id)
LEFT JOIN ingestion_jobs j ON j.ingestion_job_id=t.job_id
ORDER BY t.job_id LIMIT %s
"""


class Stop(RuntimeError):
    """Fixed code only; never wrap driver messages or input values."""


def require(condition, code):
    if not condition:
        raise Stop(code)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    with Path(path).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(Path(path).read_bytes() == raw, "readback")


def load_protocol(path):
    raw = Path(path).read_bytes()
    p = json.loads(raw)
    require(p["recipe"] == "official_provenance_presence_v1", "recipe")
    bindings = {str(Path(k).resolve()): v for k, v in p["files_sha256"].items()}
    runtime = p["runtime"]
    for name, expected in runtime["files_sha256"].items():
        name = str(Path(name).resolve())
        require(name not in bindings or bindings[name] == expected, "binding_conflict")
        bindings[name] = expected
    require(str(Path(sys.executable).resolve()) == runtime["python_executable"], "python")
    for name in [__file__, p["target_ids_path"], p["connection_source_path"]]:
        require(str(Path(name).resolve()) in bindings, "required_binding")
    verify_files(bindings)
    target_bytes = Path(p["target_ids_path"]).read_bytes()
    require(hashlib.sha256(target_bytes).hexdigest()
            == bindings[str(Path(p["target_ids_path"]).resolve())], "target_bytes_changed")
    ids = json.loads(target_bytes)["race_ids"]
    require(type(ids) is list and len(ids) == 2995, "target_count")
    require(all(type(v) is str and re.fullmatch(r"[0-9]{12}", v) for v in ids), "target_format")
    require(ids == sorted(set(ids)), "target_unique")
    require(sum(v.startswith("2025") for v in ids) == 797, "target2025")
    require(sum(v.startswith("2026") for v in ids) == 2198, "target2026")
    return p, ids, bindings, hashlib.sha256(raw).hexdigest()


def verify_files(bindings):
    for name, expected in bindings.items():
        require(file_sha(name) == expected, "binding_changed")


def verify_loaded(bindings):
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name:
            continue
        path = Path(name)
        if path.suffix == ".pyc":
            path = Path(importlib.util.source_from_cache(str(path)))
        require(str(path.resolve()) in bindings, "unbound_loaded_origin")


def connection_getter(source, namespace_os, expected_sha):
    """Compile only the frozen helper AST, without importing its module/factory."""
    raw = Path(source).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_sha, "getter_bytes_changed")
    tree = ast.parse(raw)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "get_database_url"]
    require(len(functions) == 1, "getter_definition")
    function = functions[0]
    require(not function.decorator_list and not function.args.args
            and not function.args.defaults, "getter_signature")
    calls = sorted(ast.unparse(n.func) for n in ast.walk(function) if isinstance(n, ast.Call))
    require(calls == ["RuntimeError", "os.getenv"], "getter_calls")
    require([type(n).__name__ for n in function.body] == ["Assign", "If", "Return"], "getter_body")
    require(all(isinstance(n.value, ast.Name) and n.value.id == "url"
                for n in ast.walk(function) if isinstance(n, ast.Return)), "getter_return")
    require(function.returns is None or (isinstance(function.returns, ast.Name)
            and function.returns.id == "str"), "getter_annotation")
    scope = {"os": namespace_os, "RuntimeError": RuntimeError, "str": str, "__builtins__": {}}
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "<frozen-connection-helper>", "exec"), scope)
    return scope["get_database_url"]


def connection_kwargs(value):
    require(type(value) is str and len(value) <= 8192, "connection_format")
    try:
        u = urlsplit(value)
        port = u.port
    except Exception:
        raise Stop("connection_format") from None
    require(u.scheme in {"postgresql", "postgres", "postgresql+psycopg"}, "connection_scheme")
    require(bool(u.hostname) and port is not None and bool(u.username)
            and u.path.startswith("/") and len(u.path) > 1 and not u.fragment, "connection_fields")
    query = parse_qsl(u.query, keep_blank_values=True)
    require(len(query) <= 1 and all(k == "sslmode" for k, _ in query), "connection_options")
    sslmode = query[0][1] if query else "prefer"
    require(sslmode in {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}, "sslmode")
    return dict(host=u.hostname, port=port, user=unquote(u.username),
                password=unquote(u.password or ""), dbname=unquote(u.path[1:]),
                sslmode=sslmode, passfile=os.devnull, connect_timeout=5,
                options=OPTIONS, autocommit=True,
                application_name="highhit_provenance_presence")


def closure(rows, ids, key):
    require(len(rows) == len(ids), "closure_count")
    values = [str(r[key]) for r in rows]
    require(len(set(values)) == len(values) and set(values) == set(ids), "closure_keys")


def transaction_metadata(rows):
    require(all(r["ro"] == "on" and r["isolation"] == "repeatable read"
                and r["timeout"] == "5s" for r in rows), "transaction_state")


def new_diagnostics():
    result = {"primary_failure_phase": None, "operation_phase_before_cleanup": None,
              "connect_attempted": False, "connect_succeeded": False,
              "connection_close_attempted": False, "connection_close_succeeded": False,
              "cleanup_failures": []}
    for name in ("begin", "q1", "q2", "rollback"):
        result.update({name + "_attempted": False, name + "_succeeded": False,
                       name + "_cursor_close_attempted": False,
                       name + "_cursor_close_succeeded": False})
    result.update(q1_returned=None, q2_returned=None)
    return result


def control(connection, sql, name, diagnostics):
    diagnostics[name + "_attempted"] = True
    cursor = connection.execute(sql)
    diagnostics[name + "_succeeded"] = True
    diagnostics[name + "_cursor_close_attempted"] = True
    cursor.close()
    diagnostics[name + "_cursor_close_succeeded"] = True


def query(cursor_factory, sql, params, expected, diagnostics, name):
    cursor, primary, rows = None, None, None
    diagnostics[name + "_attempted"] = True
    try:
        cursor = cursor_factory(sql, params)
        diagnostics[name + "_succeeded"] = True
        rows = cursor.fetchmany(expected + 1)
        diagnostics[name + "_returned"] = len(rows)
        require(len(rows) <= expected, "sentinel")
    except Exception as error:
        primary = error
    finally:
        if cursor is not None:
            diagnostics[name + "_cursor_close_attempted"] = True
            try:
                cursor.close()
                diagnostics[name + "_cursor_close_succeeded"] = True
            except Exception:
                diagnostics["cleanup_failures"].append(name + "_cursor_close_failed")
    if primary is not None:
        raise primary
    require(diagnostics[name + "_cursor_close_succeeded"], "cursor_close_failed")
    return rows


def uuid_text(value):
    text = str(value)
    require(bool(re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", text)), "job_id")
    return text.lower()


def timestamp(value):
    if value is None:
        return None
    require(isinstance(value, dt.datetime) and value.tzinfo is not None, "timestamp")
    return value.astimezone(dt.timezone.utc).isoformat()


def clean_key_metadata(items):
    require(type(items) is list and len(items) == len(KEYS), "summary_shape")
    require(sorted(x["key"] for x in items) == sorted(KEYS), "summary_keys")
    result = []
    for x in items:
        require(set(x) == {"key", "present", "type", "hash", "complete"}, "summary_columns")
        require(type(x["present"]) is bool, "summary_presence")
        require(x["type"] in {None, "string", "boolean", "number", "object", "array", "null"}, "summary_type")
        require(x["hash"] is None or (x["key"] in HASH_KEYS and type(x["hash"]) is str
                and re.fullmatch(r"[0-9a-fA-F]{64}", x["hash"])), "summary_hash")
        require(x["complete"] in {None, "true", "false", "complete"}, "summary_complete")
        result.append(x)
    return result


def collect(connection, ids, diagnostics=None):
    """Autocommit connection; one explicit BEGIN, at most two data SELECTs."""
    diagnostics = new_diagnostics() if diagnostics is None else diagnostics
    phase, primary = "begin", None
    try:
        control(connection, BEGIN, "begin", diagnostics)
        phase = "q1"
        races = query(connection.execute, Q1, (list(SOURCES), ids, "exotic_payouts", len(ids) + 1), len(ids), diagnostics, "q1")
        phase = "q1_validation"
        closure(races, ids, "race_id")
        transaction_metadata(races)
        job_ids = sorted({uuid_text(r["ingestion_job_id"]) for r in races
                          if r["ingestion_job_id"] is not None})
        jobs = []
        if job_ids:
            phase = "q2"
            jobs = query(connection.execute, Q2,
                         (list(SOURCES), list(STATUSES), list(HASH_KEYS), list(KEYS), job_ids, len(job_ids) + 1),
                         len(job_ids), diagnostics, "q2")
            phase = "q2_validation"
            closure(jobs, job_ids, "job_id")
        phase = "metadata_validation"
        require(len(races) + len(jobs) <= CAP, "total_cap")
        clean_races, clean_jobs = [], []
        for r in races:
            require(type(r["present"]) is bool and r["source"] in (*SOURCES, "unknown"), "race_metadata")
            clean_races.append(dict(race_id=r["race_id"], present=r["present"], source=r["source"],
                                    job_id=uuid_text(r["ingestion_job_id"]) if r["ingestion_job_id"] else None,
                                    **{k: timestamp(r[k]) for k in ("official_at", "observed_at", "created_at", "updated_at", "snapshot_at")}))
        for r in jobs:
            require(type(r["present"]) is bool and type(r["job_type_present"]) is bool, "job_metadata")
            require(r["source"] in (*SOURCES, "unknown") and r["status"] in (*STATUSES, "unknown"), "job_classes")
            require(r["summary_type"] in {None, "object", "array", "string", "number", "boolean", "null"}, "job_summary_type")
            require(r["summary_bytes"] is None or (type(r["summary_bytes"]) is int and r["summary_bytes"] >= 0), "job_summary_size")
            clean_jobs.append(dict(job_id=uuid_text(r["job_id"]), present=r["present"], source=r["source"],
                                   status=r["status"], job_type_present=r["job_type_present"],
                                   summary_type=r["summary_type"], summary_bytes=r["summary_bytes"],
                                   key_metadata=clean_key_metadata(r["key_metadata"]),
                                   **{k: timestamp(r[k]) for k in ("started_at", "completed_at", "created_at", "updated_at")}))
        phase = "diagnostic_complete"
    except Exception as error:
        primary = error
        diagnostics["primary_failure_phase"] = phase
    finally:
        diagnostics["operation_phase_before_cleanup"] = phase
        try:
            control(connection, "ROLLBACK", "rollback", diagnostics)
        except Exception:
            diagnostics["cleanup_failures"].append(
                "rollback_cursor_close_failed" if diagnostics["rollback_succeeded"] else "rollback_execute_failed")
        finally:
            diagnostics["connection_close_attempted"] = True
            try:
                connection.close()
                diagnostics["connection_close_succeeded"] = True
            except Exception:
                diagnostics["cleanup_failures"].append("connection_close_failed")
    if primary is not None:
        raise primary
    require(not diagnostics["cleanup_failures"], "cleanup_failed")
    return clean_races, clean_jobs, dict(rollback=diagnostics["rollback_succeeded"],
                                        closed=diagnostics["connection_close_succeeded"])


def run(protocol_path, out):
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=False, parents=True)
    phase = "protocol"
    diagnostics = new_diagnostics()
    try:
        p, ids, bindings, protocol_sha = load_protocol(protocol_path)
        getter = connection_getter(p["connection_source_path"], os,
                                   bindings[str(Path(p["connection_source_path"]).resolve())])
        phase = "connection_preflight"
        require(not any(k.startswith("PG") for k in os.environ), "libpq_environment_present")
        try:
            value = getter()
        except Exception:
            raise Stop("connection_value_unavailable") from None
        kwargs = connection_kwargs(value)
        del value
        phase = "driver_runtime"
        import psycopg
        from psycopg.rows import dict_row

        verify_loaded(bindings)
        verify_files(bindings)
        phase = "connect"
        diagnostics["connect_attempted"] = True
        connection = psycopg.connect(**kwargs, row_factory=dict_row)
        diagnostics["connect_succeeded"] = True
        del kwargs
        phase = "read_only_diagnostic"
        races, jobs, cleanup = collect(connection, ids, diagnostics)
        phase = "final_bindings"
        verify_loaded(bindings)
        verify_files(bindings)
        require(file_sha(protocol_path) == protocol_sha, "protocol_changed")
        save(out / "coordinator-private.json", {"races": races, "jobs": jobs})
        result = dict(status="PRESENCE_DIAGNOSTIC_ONLY_NOT_AUTHENTICATED_SETTLEMENT",
                      target_races=len(ids), provenance_present=sum(r["present"] for r in races),
                      race_job_references=sum(r["job_id"] is not None for r in races),
                      unique_jobs=len(jobs), jobs_present=sum(r["present"] for r in jobs),
                      key_presence={k: sum(x["present"] for j in jobs for x in j["key_metadata"] if x["key"] == k) for k in KEYS},
                      data_selects=1 + bool(jobs), returned_rows=len(races) + len(jobs),
                      cleanup=cleanup, diagnostics=diagnostics, protocol_sha256=protocol_sha,
                      private_sha256=file_sha(out / "coordinator-private.json"),
                      new_labels=0, fits=0, ROI=0, HTTP=0, DB_mutations=0,
                      formally_authenticated=False, can_adopt=False)
        save(out / "summary.json", result)
        print(json.dumps({k: result[k] for k in ("status", "target_races", "provenance_present", "unique_jobs", "jobs_present")}))
        return 0
    except Exception as error:
        # Never stringify exceptions: driver/parser messages may contain credentials.
        code = error.args[0] if type(error) is Stop else "non_guard_exception"
        require(type(code) is str and re.fullmatch(r"[a-z0-9_]+", code), "unsafe_error_code")
        if diagnostics["primary_failure_phase"] is None:
            diagnostics["primary_failure_phase"] = phase
        failure = dict(status="STOP_NO_AUTOMATIC_RETRY", phase=phase, code=code,
                       exception_class=type(error).__name__, diagnostics=diagnostics, can_adopt=False)
        save(out / "failure.json", failure)
        print(json.dumps(failure))
        return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    return run(args.protocol, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
