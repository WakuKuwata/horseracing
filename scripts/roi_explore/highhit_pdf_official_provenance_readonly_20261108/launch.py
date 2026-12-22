"""Secret provider for one frozen provenance child; parent never connects."""

import argparse
import ast
import hashlib
import importlib.util
import ipaddress
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import time
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit


ROOT = Path(__file__).resolve().parents[3]
PRODUCER = ROOT / "scripts/roi_explore/highhit_inventory_20261107.py"
CHILD = Path(__file__).with_name("run.py")
REVIEW_SHA = "17a01ea921f4620c394c84920dbfd7b549ca645090de023fbcc19dfecdd7a8e2"
FIELDS = ("host", "port", "user", "dbname", "password")
SSL_MODES = {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}
MAX_OUTPUT = 65536
CHILD_TIMEOUT = 60


class Stop(RuntimeError):
    """Only fixed non-sensitive codes may be constructed."""


def need(value, code):
    if not value:
        raise Stop(code)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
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
    need(Path(path).read_bytes() == raw, "readback")


def verify_files(bindings):
    for path, expected in bindings.items():
        need(sha_file(path) == expected, "binding_changed")


def verify_loaded(bindings):
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name:
            continue
        path = Path(name)
        if path.suffix == ".pyc":
            path = Path(importlib.util.source_from_cache(str(path)))
        need(str(path.resolve()) in bindings, "unbound_origin")


def load_protocol(path):
    raw = Path(path).read_bytes()
    p = json.loads(raw)
    need(p["recipe"] == "official_provenance_secret_provider_v1", "recipe")
    need(str(Path(sys.executable).resolve()) == p["runtime"]["python_executable"], "python")
    bindings = {}
    for group in (p["files_sha256"], p["runtime"]["files_sha256"]):
        for name, expected in group.items():
            name = str(Path(name).resolve())
            need(name not in bindings or bindings[name] == expected, "binding_conflict")
            bindings[name] = expected
    for name in (__file__, PRODUCER, CHILD, p["producer_review_path"], p["child_protocol_path"]):
        need(str(Path(name).resolve()) in bindings, "required_binding")
    verify_files(bindings)
    return p, bindings, sha_bytes(raw)


def select_literal(raw, expected_sha):
    """Called only after runtime freeze. Never import or execute the producer."""
    need(sha_bytes(raw) == expected_sha, "producer_sha")
    tree = ast.parse(raw)
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and n.lineno == 131 and isinstance(n.func, ast.Attribute)
               and isinstance(n.func.value, ast.Name)
               and n.func.value.id == "psycopg" and n.func.attr == "connect"]
    need(len(matches) == 1, "producer_call")
    call = matches[0]
    need(len(call.args) == 1 and isinstance(call.args[0], ast.Constant)
         and type(call.args[0].value) is str, "producer_positional")
    need(len(call.keywords) == 1 and call.keywords[0].arg == "options"
         and isinstance(call.keywords[0].value, ast.Constant)
         and type(call.keywords[0].value.value) is str, "producer_keyword_shape")
    # The producer's original options keyword is intentionally never evaluated.
    return call.args[0].value


def url_fields(url):
    u = urlsplit(url)
    need(u.scheme == "postgresql" and not u.fragment, "url_roundtrip")
    return dict(host=u.hostname, port=str(u.port), user=unquote(u.username or ""),
                dbname=unquote(u.path[1:]), password=unquote(u.password or ""))


def encoded_child_url(dsn, parser):
    try:
        values = parser(dsn)
    except Exception:
        raise Stop("conninfo_parse_failed") from None
    need(type(values) is dict and set(values).issubset({*FIELDS, "sslmode"}), "conninfo_options")
    need(all(k in values and type(values[k]) is str and bool(values[k]) for k in FIELDS), "conninfo_explicit_fields")
    host, port = values["host"], values["port"]
    need(host == host.lower() and not any(c in host for c in ",/\\@?# \t\r\n"), "single_host")
    if ":" in host:
        try:
            ipaddress.IPv6Address(host)
        except Exception:
            raise Stop("single_host") from None
        host_component = "[" + host + "]"
    else:
        need(bool(re.fullmatch(r"[a-z0-9._-]+", host)), "single_host")
        host_component = host
    need(bool(re.fullmatch(r"[0-9]+", port)) and 1 <= int(port) <= 65535
         and str(int(port)) == port, "single_port")
    sslmode = values.get("sslmode")
    need(sslmode is None or sslmode in SSL_MODES, "sslmode")
    url = ("postgresql://" + quote(values["user"], safe="") + ":"
           + quote(values["password"], safe="") + "@" + host_component + ":"
           + port + "/" + quote(values["dbname"], safe=""))
    if sslmode is not None:
        url += "?" + urlencode({"sslmode": sslmode})
    need(url_fields(url) == {k: values[k] for k in FIELDS}, "five_field_roundtrip")
    need(parse_qsl(urlsplit(url).query) == ([] if sslmode is None else [("sslmode", sslmode)]), "ssl_roundtrip")
    return url


def child_environment(parent, url):
    need("DATABASE_URL" not in parent, "existing_provider_environment")
    need(not any(k.startswith("PG") for k in parent), "libpq_environment_present")
    env = dict(parent)
    env["DATABASE_URL"] = url
    return env


def capture_child(argv, env):
    """Bound both in-memory pipes. Raw output is never written to disk."""
    selector = selectors.DefaultSelector()
    process = None
    chunks = {"stdout": bytearray(), "stderr": bytearray()}
    start = time.monotonic()
    try:
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   shell=False, close_fds=True)
        for name in chunks:
            stream = getattr(process, name)
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, name)
        while selector.get_map():
            need(time.monotonic() - start < CHILD_TIMEOUT, "child_timeout")
            for key, _ in selector.select(timeout=0.1):
                capacity = MAX_OUTPUT - sum(len(v) for v in chunks.values())
                block = os.read(key.fd, min(8192, capacity + 1))
                if not block:
                    selector.unregister(key.fileobj)
                    continue
                chunks[key.data].extend(block)
                need(sum(len(v) for v in chunks.values()) <= MAX_OUTPUT, "child_output_cap")
        remaining = max(0.01, CHILD_TIMEOUT - (time.monotonic() - start))
        return process.wait(timeout=remaining), bytes(chunks["stdout"]), bytes(chunks["stderr"])
    finally:
        try:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        finally:
            selector.close()
            if process is not None:
                process.stdout.close()
                process.stderr.close()


def clean_child_result(code, stdout, stderr):
    need(type(code) is int and code == 0, "child_failed")
    need(not stderr, "child_stderr")
    need(type(stdout) is bytes and len(stdout) <= MAX_OUTPUT, "child_output_cap")
    try:
        result = json.loads(stdout)
    except Exception:
        raise Stop("child_output_format") from None
    need(type(result) is dict and set(result) == {
        "status", "target_races", "provenance_present", "unique_jobs", "jobs_present"}, "child_output_keys")
    need(result["status"] == "PRESENCE_DIAGNOSTIC_ONLY_NOT_AUTHENTICATED_SETTLEMENT", "child_status")
    need(all(type(result[k]) is int and 0 <= result[k] <= 2995
             for k in result if k != "status"), "child_counts")
    need(result["target_races"] == 2995 and result["jobs_present"] <= result["unique_jobs"], "child_count_closure")
    return result


def safe_failure(phase, error):
    code = error.args[0] if type(error) is Stop else "non_guard_exception"
    need(type(code) is str and bool(re.fullmatch(r"[a-z0-9_]+", code)), "unsafe_error_code")
    return dict(status="STOP_NO_AUTOMATIC_RETRY", phase=phase, code=code,
                exception_class=type(error).__name__, parent_connections=0)


def run(protocol_path, out):
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    phase = "protocol"
    child_exit = None
    try:
        p, bindings, protocol_sha = load_protocol(protocol_path)
        phase = "pure_parser_runtime"
        from psycopg.conninfo import conninfo_to_dict

        verify_loaded(bindings)
        verify_files(bindings)
        phase = "producer_anchor"
        review_bytes = Path(p["producer_review_path"]).read_bytes()
        need(sha_bytes(review_bytes) == REVIEW_SHA, "producer_review_sha")
        review = json.loads(review_bytes)
        need(Path(review["source_path"]).resolve() == PRODUCER.resolve(), "producer_review_path")
        raw = PRODUCER.read_bytes()
        need(sha_bytes(raw) == bindings[str(PRODUCER.resolve())], "producer_retained_bytes")
        phase = "secret_in_memory"
        literal = select_literal(raw, review["source_sha256"])
        url = encoded_child_url(literal, conninfo_to_dict)
        del literal, raw
        env = child_environment(os.environ, url)
        del url
        phase = "child"
        child_exit, stdout, stderr = capture_child(
            [sys.executable, str(CHILD), "--protocol", str(p["child_protocol_path"]),
             "--out", str(out / "child")], env)
        del env
        summary = clean_child_result(child_exit, stdout, stderr)
        del stdout, stderr
        phase = "final_bindings"
        verify_files(bindings)
        verify_loaded(bindings)
        need(sha_file(protocol_path) == protocol_sha, "protocol_changed")
        result = dict(status="FROZEN_CHILD_PRESENCE_DIAGNOSTIC_COMPLETE", child=summary,
                      child_exit=child_exit, parent_connections=0,
                      provider_protocol_sha256=protocol_sha,
                      producer_source_sha256=review["source_sha256"],
                      producer_call_line=131, producer_imported_or_executed=False,
                      secrets_persisted=False, labels=0, fits=0, ROI=0, HTTP=0,
                      can_adopt=False, formally_authenticated=False)
        save(out / "provider-summary.json", result)
        print(json.dumps({k: result[k] for k in ("status", "child_exit", "parent_connections")}))
        return 0
    except Exception as error:
        result = safe_failure(phase, error)
        result["child_exit"] = child_exit
        save(out / "provider-failure.json", result)
        print(json.dumps(result))
        return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    return run(args.protocol, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
