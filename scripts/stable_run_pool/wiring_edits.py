"""束縛された 2 ファイル(振り分け・生成)への v40 の追加分。土台は v38 と障害 v10 が入った今の本番の 2 ファイル。

v40 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v38 の仕組みを v40 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'CARRY_STAGE_MODEL = "jrdb-stable-pl-flat-past-gap-v38"\n',
        'CARRY_STAGE_MODEL = "jrdb-stable-pl-flat-past-gap-v38"\n'
        "# v36 moved by the gaps of v38 and by the past runs, each weighed by how close it is to today's race.\n"
        'RUN_POOL_MODEL = "jrdb-stable-pl-flat-past-runs-v40"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    RUN_POOL_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def run_pool_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / RUN_POOL_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def run_pool_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, run_pool_path, RUN_POOL_MODEL, "RUN_POOL", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = run_pool_parent_for(root, day, now=now, post=post)\n"
        "    pooled = run_pool_for(root, day, now=now)\n"
        "    if pooled is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == pooled["parent_model"] == CARRY_STAGE_MODEL\n'
        '            and parent["release_sha"] == pooled["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == pooled["base_release_sha"]\n'
        '            and parent["valid_until"] == pooled["valid_until"],\n'
        '            "STABLE_RUN_POOL_PARENT_CHANGED")\n'
        "    return pooled\n"
        "\n\n"
        "def run_pool_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_carry_stage import bundle as carry_stage\n"
        "\n"
        "            first = carry_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_run_pool import bundle as run_pool\n"
        "\n"
        "            first = run_pool.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_carry_stage import bundle as carry_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & carry_stage.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_run_pool import bundle as run_pool\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & run_pool.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.CARRY_STAGE_MODEL:\n',
        '    if selected and selected["model_version"] == serving.RUN_POOL_MODEL:\n'
        "        # v38 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_run_pool import bundle as run_pool\n"
        "\n"
        "        parent = serving.run_pool_parent_for(ROOT, day, now=now)\n"
        "        return run_pool.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.CARRY_STAGE_MODEL:\n',
    ),
)
