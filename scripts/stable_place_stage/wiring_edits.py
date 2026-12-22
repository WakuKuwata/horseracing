"""束縛された 2 ファイル(振り分け・生成)への v35 の追加分。土台は v34 が入った今の本番の 2 ファイル。

v35 の採用記録がなければ、書く値は今とまったく同じ。1 つだけ、段の計算が失敗した朝の扱いを直す:今は v33 が全レース書けて
いると次の実行が計算の前に終わり、v34 がその日は埋まらない。追加分は、1 回目と同じ締切で行を作り直して埋める。
"""

from __future__ import annotations

SERVING = (
    (
        'OUTCOME_STAGE_MODEL = "jrdb-stable-pl-flat-outcome-stage-v34"\n',
        'OUTCOME_STAGE_MODEL = "jrdb-stable-pl-flat-outcome-stage-v34"\n'
        "# v34 with top 2 / top 3 moved by their own stages (win unchanged).\n"
        'PLACE_STAGE_MODEL = "jrdb-stable-pl-flat-place-stage-v35"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    PLACE_STAGE_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def place_stage_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / PLACE_STAGE_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def place_stage_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, place_stage_path, PLACE_STAGE_MODEL, "PLACE_STAGE", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = place_stage_parent_for(root, day, now=now, post=post)\n"
        "    place = place_stage_for(root, day, now=now)\n"
        "    if place is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == place["parent_model"] == OUTCOME_STAGE_MODEL\n'
        '            and parent["release_sha"] == place["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == place["base_release_sha"]\n'
        '            and parent["valid_until"] == place["valid_until"],\n'
        '            "STABLE_PLACE_STAGE_PARENT_CHANGED")\n'
        "    return place\n"
        "\n\n"
        "def place_stage_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        '            rows, declared = _forecast_rows(day, members, cutoff, posts, now, (1, 2))\n',
        "            from scripts.stable_place_stage import bundle as place_stage\n"
        "\n"
        "            first = place_stage.retry_cutoff(ROOT, day, cutoff, now)\n"
        "            if first < cutoff:  # a stage failed on the first run's forecasts: the same rows again, as of then\n"
        "                cutoff = first\n"
        "                members = _member_subset(collector, cutoff, required=False)\n"
        '                common.require(KINDS <= members.keys(), "STABLE_MORNING_SOURCES_INCOMPLETE")\n'
        "            rows, declared = _forecast_rows(day, members, cutoff, posts, now, (1, 2))\n",
    ),
    (
        "    pending_races = set().union(*pending.values())\n",
        "    pending_races = set().union(*pending.values())\n"
        "    if annual is not None:  # v33 is there but a stage above it is not: the rows are needed again\n"
        "        from scripts.stable_place_stage import bundle as place_stage\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & place_stage.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.OUTCOME_STAGE_MODEL:\n',
        '    if selected and selected["model_version"] == serving.PLACE_STAGE_MODEL:\n'
        "        # v34 and everything below it are written first, so a failure of the place stages leaves them in place.\n"
        "        from scripts.stable_place_stage import bundle as place_stage\n"
        "\n"
        "        parent = serving.place_stage_parent_for(ROOT, day, now=now)\n"
        "        return place_stage.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.OUTCOME_STAGE_MODEL:\n',
    ),
)
