"""束縛された 2 ファイル(振り分け・生成)への v48 の追加分。土台は v44 が入った今の本番の 2 ファイル。

v48 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v44 の仕組みを v48 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'RUN_YEARS_MODEL = "jrdb-stable-pl-flat-run-years-v44"\n',
        'RUN_YEARS_MODEL = "jrdb-stable-pl-flat-run-years-v44"\n'
        "# v44 moved by an ability solved over every horse's past runs at once (no price of the day).\n"
        'ABILITY_MODEL = "jrdb-stable-pl-flat-ability-v48"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    ABILITY_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def ability_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / ABILITY_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def ability_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, ability_path, ABILITY_MODEL, "ABILITY", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = ability_parent_for(root, day, now=now, post=post)\n"
        "    solved = ability_for(root, day, now=now)\n"
        "    if solved is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == solved["parent_model"] == RUN_YEARS_MODEL\n'
        '            and parent["release_sha"] == solved["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == solved["base_release_sha"]\n'
        '            and parent["valid_until"] == solved["valid_until"],\n'
        '            "STABLE_ABILITY_PARENT_CHANGED")\n'
        "    return solved\n"
        "\n\n"
        "def ability_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_run_years import bundle as run_years\n"
        "\n"
        "            first = run_years.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_ability_stage import bundle as ability_stage\n"
        "\n"
        "            first = ability_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_run_years import bundle as run_years\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & run_years.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_ability_stage import bundle as ability_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & ability_stage.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.RUN_YEARS_MODEL:\n',
        '    if selected and selected["model_version"] == serving.ABILITY_MODEL:\n'
        "        # v44 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_ability_stage import bundle as ability_stage\n"
        "\n"
        "        parent = serving.ability_parent_for(ROOT, day, now=now)\n"
        "        return ability_stage.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.RUN_YEARS_MODEL:\n',
    ),
)
