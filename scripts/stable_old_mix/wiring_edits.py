"""束縛された 2 ファイル(振り分け・生成)への v54 の追加分。土台は v50 が入った今の本番の 2 ファイル。

v54 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v50 の仕組みを v54 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'PEOPLE_MODEL = "jrdb-stable-pl-flat-people-v50"\n',
        'PEOPLE_MODEL = "jrdb-stable-pl-flat-people-v50"\n'
        "# v50 with its three probabilities moved by the night's forecast of the six old models (no price of the day).\n"
        'OLD_MIX_MODEL = "jrdb-stable-pl-flat-old-mix-v54"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    OLD_MIX_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def old_mix_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / OLD_MIX_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def old_mix_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, old_mix_path, OLD_MIX_MODEL, "OLD_MIX", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = old_mix_parent_for(root, day, now=now, post=post)\n"
        "    mixed = old_mix_for(root, day, now=now)\n"
        "    if mixed is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == mixed["parent_model"] == PEOPLE_MODEL\n'
        '            and parent["release_sha"] == mixed["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == mixed["base_release_sha"]\n'
        '            and parent["valid_until"] == mixed["valid_until"],\n'
        '            "STABLE_OLD_MIX_PARENT_CHANGED")\n'
        "    return mixed\n"
        "\n\n"
        "def old_mix_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_people_stage import bundle as people_stage\n"
        "\n"
        "            first = people_stage.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_old_mix import bundle as old_mix\n"
        "\n"
        "            first = old_mix.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_people_stage import bundle as people_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & people_stage.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_old_mix import bundle as old_mix\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & old_mix.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.PEOPLE_MODEL:\n',
        '    if selected and selected["model_version"] == serving.OLD_MIX_MODEL:\n'
        "        # v50 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_old_mix import bundle as old_mix\n"
        "\n"
        "        parent = serving.old_mix_parent_for(ROOT, day, now=now)\n"
        "        return old_mix.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.PEOPLE_MODEL:\n',
    ),
)
