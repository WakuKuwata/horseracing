"""229 J9: J7 の配線(J5 + J6 + J7)を当てた 2 ファイルに O11(O10 の土台の後ろに補正の段を入れた版)を足す編集。

`j9_release patch` がこれで `j9-wiring.patch` を作る。土台は J7 を当てた後のファイル(J7 の after の sha)。
- 振り分け:版名 O11、期間つきの採用記録 `obstacle-k-stage-2027h1-active.json`(J3 と同じ検査)と封印つきの停止記録、
  親 O10 の採用記録との一致。O11 は O10 が使われる日にだけ使われる(O10 を止めた日からは O11 も使われず v7 に戻る)。
  O11 を止めた日からは O10 に戻る。
- 生成:親 O10 を先に書いてから(その中で v7 までが先に書かれる)O11 を書く。O11 の計算は `o11_release.predict`。
  その日の朝の KYI は生成の朝の材料(`members["KYI"]`)から渡す。O10 が書けない朝は O11 も書かない。
"""

from __future__ import annotations

SERVING = (
    (
        'OBSTACLE_K_2027H1_MODEL = "jrdb-stable-pl-obstacle-k-2027h1-v10"\n',
        'OBSTACLE_K_2027H1_MODEL = "jrdb-stable-pl-obstacle-k-2027h1-v10"\n'
        "# 229 J9: O10 with the stage (win / top2 / top3) between its foundation and the v2-v7 chain (parent O10).\n"
        'OBSTACLE_K_STAGE_2027H1_MODEL = "jrdb-stable-pl-obstacle-k-stage-2027h1-v11"\n',
    ),
    (
        "OBSTACLE_HALFYEAR_MODEL, OBSTACLE_HALFYEAR_2027H1_MODEL, OBSTACLE_K_2027H1_MODEL}\n",
        "OBSTACLE_HALFYEAR_MODEL, OBSTACLE_HALFYEAR_2027H1_MODEL, OBSTACLE_K_2027H1_MODEL, OBSTACLE_K_STAGE_2027H1_MODEL}\n",
    ),
    (
        "def obstacle_k_2027h1_release_path(root: Path) -> Path:\n",
        "def obstacle_k_stage_2027h1_release_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "releases" / OBSTACLE_K_STAGE_2027H1_MODEL / "manifest.json"\n'
        "\n\n"
        "def obstacle_k_stage_2027h1_activation_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "obstacle-k-stage-2027h1-active.json"\n'
        "\n\n"
        "def obstacle_k_stage_2027h1_stop_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "obstacle-k-stage-2027h1-stop.json"\n'
        "\n\n"
        "def obstacle_k_2027h1_release_path(root: Path) -> Path:\n",
    ),
    (
        "def obstacle_k_2027h1_activation(root: Path, *, now):\n",
        "def obstacle_k_stage_2027h1_activation(root: Path, *, now):\n"
        "    return _halfyear_2027h1_activation(\n"
        "        obstacle_k_stage_2027h1_activation_path(root), OBSTACLE_K_STAGE_2027H1_MODEL,\n"
        '        "obstacle_k_2027h1_release_sha", now=now, track_code=OBSTACLE_TRACK_CODE,\n'
        "    )\n"
        "\n\n"
        "def obstacle_k_2027h1_activation(root: Path, *, now):\n",
    ),
    (
        "def obstacle_k_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
        "def obstacle_k_stage_2027h1_in_use(root: Path, day: dt.date, *, now):\n"
        "    value = obstacle_k_stage_2027h1_activation(root, now=now)\n"
        "    stop = _halfyear_2027h1_stop(obstacle_k_stage_2027h1_stop_path(root), value, now=now)\n"
        "    return value, _halfyear_2027h1_in_use(value, stop, day)\n"
        "\n\n"
        "def obstacle_k_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
    ),
    (
        "    k_2027h1, use_k_2027h1 = obstacle_k_2027h1_in_use(root, day, now=now)\n",
        "    k_2027h1, use_k_2027h1 = obstacle_k_2027h1_in_use(root, day, now=now)\n"
        "    k_stage_2027h1, use_k_stage_2027h1 = obstacle_k_stage_2027h1_in_use(root, day, now=now)\n",
    ),
    (
        "                \"STABLE_OBSTACLE_K_2027H1_GENERATIONS_OVERLAP\",\n"
        "            )\n"
        "            return k_2027h1\n",
        "                \"STABLE_OBSTACLE_K_2027H1_GENERATIONS_OVERLAP\",\n"
        "            )\n"
        "            if use_k_stage_2027h1:\n"
        "                require(\n"
        '                    k_stage_2027h1["obstacle_k_2027h1_release_sha"] == k_2027h1["release_sha"]\n'
        '                    and k_stage_2027h1["base_release_sha"] == k_2027h1["base_release_sha"],\n'
        '                    "STABLE_OBSTACLE_K_STAGE_2027H1_PARENT_RELEASE_CHANGED",\n'
        "                )\n"
        "                return k_stage_2027h1\n"
        "            return k_2027h1\n",
    ),
)

FORECAST = (
    (
        "    if version in (serving.OBSTACLE_HALFYEAR_MODEL, serving.OBSTACLE_HALFYEAR_2027H1_MODEL,\n"
        "                   serving.OBSTACLE_K_2027H1_MODEL):\n",
        "    if version == serving.OBSTACLE_K_STAGE_2027H1_MODEL:\n"
        "        previous = serving.obstacle_k_2027h1_activation(ROOT, now=now)\n"
        "        morning.require(\n"
        "            previous is not None\n"
        '            and active["obstacle_k_2027h1_release_sha"] == previous["release_sha"]\n'
        '            and active["base_release_sha"] == previous["base_release_sha"],\n'
        '            "STABLE_OBSTACLE_K_STAGE_2027H1_PARENT_RELEASE_CHANGED",\n'
        "        )\n"
        "        # 229 J9: the parent O10 (and, before it, v1-v7) is written first; a failure of O11 leaves O10 in place.\n"
        "        _publish_obstacle(day, rows, posts, declared, members, cutoff, now, clock, selected=previous)\n"
        "        version_paths = {version: serving.obstacle_k_stage_2027h1_release_path}\n"
        "    elif version in (serving.OBSTACLE_HALFYEAR_MODEL, serving.OBSTACLE_HALFYEAR_2027H1_MODEL,\n"
        "                     serving.OBSTACLE_K_2027H1_MODEL):\n",
    ),
    (
        "    if version == serving.OBSTACLE_K_2027H1_MODEL:\n"
        "        # 225 J7:",
        "    if version == serving.OBSTACLE_K_STAGE_2027H1_MODEL:\n"
        "        # 229 J9: O11 = the O10 foundation -> the stage -> the unchanged v2-v7 chain; the day's KYI as for O10.\n"
        "        from scripts.stable_obstacle2007 import o11_release\n"
        "\n"
        "        values, proof = o11_release.predict(\n"
        '            ROOT, release, rows, day, cutoff, kyi_member=members.get("KYI"),\n'
        "            directory=serving.obstacle_k_stage_2027h1_release_path(ROOT).parent,\n"
        "            parent_directory=serving.obstacle_k_2027h1_release_path(ROOT).parent,\n"
        "        )\n"
        "    elif version == serving.OBSTACLE_K_2027H1_MODEL:\n"
        "        # 225 J7:",
    ),
)


def apply_edits(text, edits):
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"J9_EDIT_ANCHOR_NOT_UNIQUE: {old[:60]!r}")
        text = text.replace(old, new)
    return text
