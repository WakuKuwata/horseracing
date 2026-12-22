"""束縛された 2 ファイル(振り分け・生成)への追加分(2026-12-22)。`release patch` がこれで `wiring.patch` を作る。

土台は v33 が入った今の本番の 2 ファイル。J5〜J8(spec 221・224・228)のパッチは v29〜v33 が入る前の土台のもので、
もう当たらない。そのうち必要な所(X26 と補正の段)だけを、今の形(半期ごとの置き場と `_rolling_for`)で入れ直す。

- 振り分け:平地の親に X26(2027 年前半・親 v16)、障害の v8 の延長の記録、いちばん上に v34(v33 + 補正の段)。
- 生成:2027 年前半の日だけ 7 月版を読む(`chain_extension.extended`)。X26 の日は v16 を先に書いてから X26 以上を書く。
  v34 の日は v33 までをそのまま書いてから v34 を書く。
- 記録がなければ、どちらのファイルも今とまったく同じ動きをする。
"""

from __future__ import annotations

SERVING = (
    (
        'DIRT_EXACT_MODEL = "jrdb-stable-pl-flat-dirt-exact-v33"\n',
        "# v33's values plus the stage fitted on finish order; and the July v24 carried over 2027-H1 (parent v16).\n"
        'OUTCOME_STAGE_MODEL = "jrdb-stable-pl-flat-outcome-stage-v34"\n'
        'FLAT_EXTENDED_MODEL = "jrdb-stable-pl-flat-extended-2027h1-v26"\n'
        'DIRT_EXACT_MODEL = "jrdb-stable-pl-flat-dirt-exact-v33"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    OUTCOME_STAGE_MODEL,\n    FLAT_EXTENDED_MODEL,\n"),
    (
        "def obstacle_field_path(root, day, kind):\n",
        "def obstacle_extended_path(root, day, kind):\n"
        '    """The dated records that keep the unchanged v8 release in use after its own half-year."""\n'
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / (OBSTACLE_HALFYEAR_MODEL + "-extended") / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def obstacle_extended_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, obstacle_extended_path, OBSTACLE_HALFYEAR_MODEL, "OBSTACLE_EXTENDED", now)\n'
        "\n\n"
        "def obstacle_field_path(root, day, kind):\n",
    ),
    (
        "    halfyear = obstacle_halfyear_activation(root, now=now)\n"
        '    use_base = active is not None and day >= dt.date.fromisoformat(active["effective_date"])\n',
        "    halfyear = obstacle_halfyear_activation(root, now=now)\n"
        "    extended = obstacle_extended_for(root, day, now=now)\n"
        "    if extended is not None:\n"
        '        require(halfyear is not None and halfyear["valid_until"] <= extended["effective_date"]\n'
        '                and extended["release_sha"] == halfyear["release_sha"]\n'
        '                and extended["base_release_sha"] == halfyear["base_release_sha"]\n'
        '                and extended["obstacle_collateral_release_sha"] == halfyear["obstacle_collateral_release_sha"]\n'
        '                and type(extended["track_code"]) is int and extended["track_code"] == OBSTACLE_TRACK_CODE,\n'
        '                "STABLE_OBSTACLE_EXTENDED_RELEASE_CHANGED")\n'
        "        halfyear = extended\n"
        '    use_base = active is not None and day >= dt.date.fromisoformat(active["effective_date"])\n',
    ),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def outcome_stage_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / OUTCOME_STAGE_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def outcome_stage_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, outcome_stage_path, OUTCOME_STAGE_MODEL, "OUTCOME_STAGE", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = outcome_stage_parent_for(root, day, now=now, post=post)\n"
        "    stage = outcome_stage_for(root, day, now=now)\n"
        "    if stage is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == stage["parent_model"] == DIRT_EXACT_MODEL\n'
        '            and parent["release_sha"] == stage["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == stage["base_release_sha"]\n'
        '            and parent["valid_until"] == stage["valid_until"],\n'
        '            "STABLE_OUTCOME_STAGE_PARENT_CHANGED")\n'
        "    return stage\n"
        "\n\n"
        "def outcome_stage_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
    (
        "def flat_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def flat_extended_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / FLAT_EXTENDED_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def flat_extended_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, flat_extended_path, FLAT_EXTENDED_MODEL, "FLAT_EXTENDED", now)\n'
        "\n\n"
        "def flat_parent_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = flat_dated_parent_for(root, day, now=now, post=post)\n"
        "    extended = flat_extended_for(root, day, now=now)\n"
        "    if extended is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == extended["parent_model"] == TURF_CLOCK_PROFILE_MODEL\n'
        '            and parent["release_sha"] == extended["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == extended["base_release_sha"],\n'
        '            "STABLE_FLAT_EXTENDED_PARENT_CHANGED")\n'
        "    return extended\n"
        "\n\n"
        "def flat_dated_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        '                obstacle["obstacle_forecast"] = _publish_obstacle(\n'
        "                    day, rows, posts, declared, entry_members, cutoff, now, clock,\n"
        "                )\n",
        "                from scripts.stable_rollover2027.chain_extension import extended\n"
        "\n"
        "                with extended(ROOT, day):\n"
        '                    obstacle["obstacle_forecast"] = _publish_obstacle(\n'
        "                        day, rows, posts, declared, entry_members, cutoff, now, clock,\n"
        "                    )\n",
    ),
    (
        "                flat = _publish_flat(day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                                     stage_refined=stage_refined, runs=runs)\n",
        "                from scripts.stable_rollover2027.chain_extension import extended\n"
        "\n"
        "                with extended(ROOT, day):\n"
        "                    flat = _publish_flat(day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                                         stage_refined=stage_refined, runs=runs)\n",
    ),
    (
        "    selected = selected_override or serving.release_for(ROOT, day, now=now)\n"
        '    if selected and selected["model_version"] in (\n'
        "        serving.FLAT_ANNUAL_MODEL,",
        "    selected = selected_override or serving.release_for(ROOT, day, now=now)\n"
        '    if selected and selected["model_version"] == serving.OUTCOME_STAGE_MODEL:\n'
        "        # v33 and everything below it are written first, so a failure of the stage leaves them in place.\n"
        "        from scripts.stable_rollover2027 import stage_release\n"
        "\n"
        "        parent = serving.outcome_stage_parent_for(ROOT, day, now=now)\n"
        "        return stage_release.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        '            ROOT, selected, parent, day, cutoff, clock=clock, kyi_member=members["KYI"],\n'
        "        )\n"
        '    if selected and selected["model_version"] == serving.FLAT_EXTENDED_MODEL:\n'
        "        # The parent v16 is written first, so a failure of the extension leaves v16 in place.\n"
        "        from scripts.stable_rollover221 import v24_extension\n"
        "\n"
        "        stock = serving.turf_clock_profile_activation(ROOT, now=now)\n"
        "        arguments = (day, rows, posts, declared, members, cutoff, now, clock)\n"
        "        _publish_flat(*arguments, stage_refined=stage_refined, runs=runs, selected_override=stock)\n"
        "        record, _ = v24_extension.load(\n"
        '            ROOT, selected, stock, folder=serving.flat_extended_path(ROOT, day, "manifest").parent / "bundle",\n'
        "        )\n"
        "        return _publish_flat(*arguments, stage_refined=stage_refined, runs=runs,\n"
        "                             selected_override=stock, annual=record)\n"
        '    if selected and selected["model_version"] in (\n'
        "        serving.FLAT_ANNUAL_MODEL,",
    ),
    (
        "        else:\n"
        "            from . import stable_flat_annual_release as foundation\n",
        '        elif annual["model"] == serving.FLAT_EXTENDED_MODEL:\n'
        "            from functools import partial\n"
        "            from types import SimpleNamespace\n"
        "\n"
        "            from scripts.stable_rollover221 import v24_extension\n"
        "\n"
        "            foundation = SimpleNamespace(predict=partial(\n"
        "                v24_extension.predict,\n"
        '                folder=serving.flat_extended_path(ROOT, day, "manifest").parent / "bundle",\n'
        "            ))\n"
        "            extra.update(  # also read by v33 below, which takes no folder\n"
        '                ukc_member=members["UKC"], bac_member=members["BAC"], form_archive_sha=history_release["release_sha"],\n'
        "            )\n"
        "        else:\n"
        "            from . import stable_flat_annual_release as foundation\n",
    ),
)


def apply_edits(text, edits):
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"ROLLOVER2027_EDIT_ANCHOR: {text.count(old)} x {old[:70]!r}")
        text = text.replace(old, new)
    return text
