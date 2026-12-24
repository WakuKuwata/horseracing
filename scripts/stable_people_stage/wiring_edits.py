"""束縛された 2 ファイル(振り分け・生成)への v50 の追加分。土台は v48 が入った今の本番の 2 ファイル。

v50 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v48 の仕組みを v50 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'ABILITY_MODEL = "jrdb-stable-pl-flat-ability-v48"\n',
        'ABILITY_MODEL = "jrdb-stable-pl-flat-ability-v48"\n'
        "# v48's ability solved with the jockey and the trainer apart from the horse (no price of the day).\n"
        'PEOPLE_MODEL = "jrdb-stable-pl-flat-people-v50"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    PEOPLE_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def people_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / PEOPLE_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def people_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, people_path, PEOPLE_MODEL, "PEOPLE", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = people_parent_for(root, day, now=now, post=post)\n"
        "    apart = people_for(root, day, now=now)\n"
        "    if apart is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == apart["parent_model"] == ABILITY_MODEL\n'
        '            and parent["release_sha"] == apart["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == apart["base_release_sha"]\n'
        '            and parent["valid_until"] == apart["valid_until"],\n'
        '            "STABLE_PEOPLE_PARENT_CHANGED")\n'
        "    return apart\n"
        "\n\n"
        "def people_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_ability_stage import bundle as ability_stage\n"
        "\n"
        "            first = ability_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_people_stage import bundle as people_stage\n"
        "\n"
        "            first = people_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_ability_stage import bundle as ability_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & ability_stage.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_people_stage import bundle as people_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & people_stage.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.ABILITY_MODEL:\n',
        '    if selected and selected["model_version"] == serving.PEOPLE_MODEL:\n'
        "        # v48 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_people_stage import bundle as people_stage\n"
        "\n"
        "        parent = serving.people_parent_for(ROOT, day, now=now)\n"
        "        return people_stage.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.ABILITY_MODEL:\n',
    ),
)
