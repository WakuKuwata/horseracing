#!/bin/sh
# 197: run fits for several arms, at most $WORKERS arm-processes at once (each is 1 thread, ~4GiB).
#   scripts/jrdb_loop_probe197/run.sh <tag> <jobs> <arm> [<arm> ...]
set -u
cd "$(dirname "$0")/../.." || exit 1
tag="$1"; jobs="$2"; shift 2
logs=artifacts/jrdb-loop-probe197/logs
mkdir -p "$logs"
running=0
for arm in "$@"; do
  (
    live/.venv/bin/python -m scripts.jrdb_loop_probe197.fit --arm "$arm" --jobs "$jobs" > "$logs/fit-$tag-$arm.log" 2>&1
    echo "$arm exit=$?" >> "$logs/fit-$tag-$arm.log"
  ) &
  running=$((running + 1))
  if [ "$running" -ge "${WORKERS:-3}" ]; then
    wait
    running=0
  fi
done
wait
tail -n 1 "$logs"/fit-"$tag"-*.log
