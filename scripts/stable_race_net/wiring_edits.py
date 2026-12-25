"""束縛された 2 ファイル(振り分け・生成)への v56 の追加分。土台は v54 が入った今の本番の 2 ファイル。

v56 の採用記録がなければ、書く値は今とまったく同じ。失敗した朝の埋め直しは、v54 の仕組みを v56 まで広げた同じ関数に替える。
"""

from __future__ import annotations

SERVING = (
    (
        'OLD_MIX_MODEL = "jrdb-stable-pl-flat-old-mix-v54"\n',
        'OLD_MIX_MODEL = "jrdb-stable-pl-flat-old-mix-v54"\n'
        "# v54 with its three probabilities moved by a small neural net over the race and the past runs (no price of the day).\n"
        'RACE_NET_MODEL = "jrdb-stable-pl-flat-race-net-v56"\n',
    ),
    ("VERSIONED_MODELS = {\n", "VERSIONED_MODELS = {\n    RACE_NET_MODEL,\n"),
    (
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n",
        "def race_net_path(root, day, kind):\n"
        "    start, _ = turf_rolling_window(day)\n"
        '    return artifact_root(root) / "releases" / RACE_NET_MODEL / start.isoformat() / (kind + ".json")\n'
        "\n\n"
        "def race_net_for(root, day, *, now):\n"
        '    return _rolling_for(root, day, race_net_path, RACE_NET_MODEL, "RACE_NET", now)\n'
        "\n\n"
        "def release_for(root: Path, day: dt.date, *, now, post=None):\n"
        "    parent = race_net_parent_for(root, day, now=now, post=post)\n"
        "    netted = race_net_for(root, day, now=now)\n"
        "    if netted is None:\n"
        "        return parent\n"
        '    require(parent is not None and parent["model_version"] == netted["parent_model"] == OLD_MIX_MODEL\n'
        '            and parent["release_sha"] == netted["parent_release_sha"]\n'
        '            and parent["base_release_sha"] == netted["base_release_sha"]\n'
        '            and parent["valid_until"] == netted["valid_until"],\n'
        '            "STABLE_RACE_NET_PARENT_CHANGED")\n'
        "    return netted\n"
        "\n\n"
        "def race_net_parent_for(root: Path, day: dt.date, *, now, post=None):\n",
    ),
)
FORECAST = (
    (
        "            from scripts.stable_old_mix import bundle as old_mix\n"
        "\n"
        "            first = old_mix.retry_cutoff(ROOT, day, cutoff, now)\n",
        "            from scripts.stable_race_net import bundle as race_net\n"
        "\n"
        "            first = race_net.retry_cutoff(ROOT, day, cutoff, now)\n",
    ),
    (
        "        from scripts.stable_old_mix import bundle as old_mix\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & old_mix.waiting(ROOT, day, now).keys())\n",
        "        from scripts.stable_race_net import bundle as race_net\n"
        "\n"
        "        pending_races.update(set(rows.race_id.unique()) & race_net.waiting(ROOT, day, now).keys())\n",
    ),
    (
        '    if selected and selected["model_version"] == serving.OLD_MIX_MODEL:\n',
        '    if selected and selected["model_version"] == serving.RACE_NET_MODEL:\n'
        "        # v54 and everything below it are written first, so a failure here leaves them in place.\n"
        "        from scripts.stable_race_net import bundle as race_net\n"
        "\n"
        "        parent = serving.race_net_parent_for(ROOT, day, now=now)\n"
        "        return race_net.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=parent,\n"
        "            ),\n"
        "            ROOT, selected, parent, day, rows, clock=clock,\n"
        "        )\n"
        '    if selected and selected["model_version"] == serving.OLD_MIX_MODEL:\n',
    ),
)
