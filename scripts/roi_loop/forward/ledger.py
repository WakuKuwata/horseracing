"""forward-v1 の sha を孤立ブランチ forward-v1-ledger に 1 行追記してコミットし、そのブランチだけ push する。

  training/.venv/bin/python scripts/roi_loop/forward/ledger.py append ledger.jsonl '<json 1 行>' [--push]

共有 checkout の作業ツリーと index には触れない(hash-object・mktree・commit-tree・update-ref だけ)。
書いてよいのは sha・日付・ファイル名・件数だけ。JRDB の中身・指数・オッズは書かない(会員規約)。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF = "refs/heads/forward-v1-ledger"
ALLOWED_FILES = {"ledger.jsonl", "freeze.jsonl", "decisions.sha.jsonl"}
TRAILER = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"


def git(*args: str, data: str | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, input=data, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def current() -> tuple[str | None, dict[str, str]]:
    try:
        head = git("rev-parse", "--verify", "--quiet", REF)
    except SystemExit:
        return None, {}
    files = {}
    for line in git("ls-tree", head).splitlines():
        meta, name = line.split("\t")
        files[name] = git("cat-file", "blob", meta.split()[2]) + "\n"
    return head, files


def append(name: str, line: str, push: bool) -> None:
    assert name in ALLOWED_FILES, name
    rec = json.loads(line)  # 1 行の JSON であること
    head, files = current()
    files[name] = files.get(name, "") + json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
    entries = "".join(f"100644 blob {git('hash-object', '-w', '--stdin', data=body)}\t{n}\n"
                      for n, body in sorted(files.items()))
    tree = git("mktree", data=entries)
    msg = f"forward-v1 ledger: {name} {rec.get('kind', '')}{TRAILER}"
    commit = git("commit-tree", tree, *(("-p", head) if head else ()), data=msg)
    git("update-ref", REF, commit, head or "0" * 40)
    print(commit)
    if push:
        print(git("push", "origin", f"{REF}:{REF}"))


if __name__ == "__main__":
    if sys.argv[1] != "append":
        raise SystemExit(__doc__)
    append(sys.argv[2], sys.argv[3], "--push" in sys.argv[4:])
