"""束縛された 2 ファイル(振り分け・生成)への v60 の追加分。土台は v56 が入った今の本番の 2 ファイル。

v60 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v56 の仕組みを v60 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'RACE_NET_MODEL = "jrdb-stable-pl-flat-race-net-v56"\n',
        'RACE_NET_MODEL = "jrdb-stable-pl-flat-race-net-v56"\n'
        "# v56 with a second net beside the first, which also reads how strong the rivals of the past runs were (no price of the day).\n"
        'RIVAL_NET_MODEL = "jrdb-stable-pl-flat-rival-net-v60"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    RIVAL_NET_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def rival_net_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / RIVAL_NET_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def rival_net_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, rival_net_path, RIVAL_NET_MODEL, "RIVAL_NET", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = rival_net_parent_for(root, day, now=now, post=post)\n"
        "    rivalled = rival_net_for(root, day, now=now)\n"
        "    if rivalled is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == rivalled["parent_model"] == RACE_NET_MODEL\n'
        '            and parent["release_sha"] == rivalled["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == rivalled["base_release_sha"]\n'
        '            and parent["valid_until"] == rivalled["valid_until"],\n'
        '            "STABLE_RIVAL_NET_PARENT_CHANGED")\n'
        "    return rivalled\n"
        "\n\n"
        "def rival_net_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_race_net import bundle as race_net\n"
        "\n"
        "            first = race_net.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_rival_net import bundle as rival_net\n"
        "\n"
        "            first = rival_net.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_race_net import bundle as race_net\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & race_net.waiting(ROOT, day, clock()).keys())\n",
        "        from scripts.stable_rival_net import bundle as rival_net\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & rival_net.waiting(ROOT, day, clock()).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.RACE_NET_MODEL:\n',
        '    if selected and selected["model_version"] == serving.RIVAL_NET_MODEL:\n'
        "        # v56 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_rival_net import bundle as rival_net\n"
        "\n"
        "        parent = serving.rival_net_parent_for(ROOT, day, now=now)\n"
        "        return rival_net.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.RACE_NET_MODEL:\n',
    ),
)
