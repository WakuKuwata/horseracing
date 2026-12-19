"""225 J7: J6 の配線(J5 + `j6-wiring.patch`)を当てた 2 ファイルに O10(障害の土台を K 入りにした版)を足す編集。

`j7_release patch` がこれで `j7-wiring.patch` を作る。土台は J6 を当てた後のファイル(J6 の after の sha)。
- 振り分け:版名 O10、期間つきの採用記録 `obstacle-k-2027h1-active.json`(J3 と同じ検査)と封印つきの停止記録、
  親 v7 の一致。O9・v8 と同じ日に重なることは拒否する。O9 と同じ位置で O10 を返す。止めた日からは v7 に戻る。
- 生成:O9 の分岐を O10 にも使う(親 v7 を先に書いてから O10 を書く)。O10 の計算は `o10_release.predict`。
  その日の朝の KYI は生成の朝の材料(`members["KYI"]`)から渡す。無い・遅い朝は O10 を書かず、v7 が残る。
"""

from __future__ import annotations

SERVING = (
    (
        'OBSTACLE_HALFYEAR_2027H1_MODEL = "jrdb-stable-pl-obstacle-halfyear-2027h1-v9"\n',
        'OBSTACLE_HALFYEAR_2027H1_MODEL = "jrdb-stable-pl-obstacle-halfyear-2027h1-v9"\n'
        "# 225 J7: the 2027 first-half obstacle foundation refitted with the KYI day indices K (parent v7).\n"
        'OBSTACLE_K_2027H1_MODEL = "jrdb-stable-pl-obstacle-k-2027h1-v10"\n',
    ),
    (
        "OBSTACLE_HALFYEAR_MODEL, OBSTACLE_HALFYEAR_2027H1_MODEL}\n",
        "OBSTACLE_HALFYEAR_MODEL, OBSTACLE_HALFYEAR_2027H1_MODEL, OBSTACLE_K_2027H1_MODEL}\n",
    ),
    (
        "def obstacle_halfyear_2027h1_release_path(root: Path) -> Path:\n",
        "def obstacle_k_2027h1_release_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "releases" / OBSTACLE_K_2027H1_MODEL / "manifest.json"\n'
        "\n\n"
        "def obstacle_k_2027h1_activation_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "obstacle-k-2027h1-active.json"\n'
        "\n\n"
        "def obstacle_k_2027h1_stop_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "obstacle-k-2027h1-stop.json"\n'
        "\n\n"
        "def obstacle_halfyear_2027h1_release_path(root: Path) -> Path:\n",
    ),
    (
        "def obstacle_halfyear_2027h1_activation(root: Path, *, now):\n",
        "def obstacle_k_2027h1_activation(root: Path, *, now):\n"
        "    return _halfyear_2027h1_activation(\n"
        "        obstacle_k_2027h1_activation_path(root), OBSTACLE_K_2027H1_MODEL,\n"
        '        "obstacle_collateral_release_sha", now=now, track_code=OBSTACLE_TRACK_CODE,\n'
        "    )\n"
        "\n\n"
        "def obstacle_halfyear_2027h1_activation(root: Path, *, now):\n",
    ),
    (
        "def obstacle_halfyear_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
        "def obstacle_k_2027h1_in_use(root: Path, day: dt.date, *, now):\n"
        "    value = obstacle_k_2027h1_activation(root, now=now)\n"
        "    stop = _halfyear_2027h1_stop(obstacle_k_2027h1_stop_path(root), value, now=now)\n"
        "    return value, _halfyear_2027h1_in_use(value, stop, day)\n"
        "\n\n"
        "def obstacle_halfyear_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
    ),
    (
        "    halfyear_2027h1, use_2027h1 = obstacle_halfyear_2027h1_in_use(root, day, now=now)\n",
        "    halfyear_2027h1, use_2027h1 = obstacle_halfyear_2027h1_in_use(root, day, now=now)\n"
        "    k_2027h1, use_k_2027h1 = obstacle_k_2027h1_in_use(root, day, now=now)\n",
    ),
    (
        "        if use_2027h1:\n",
        "        if use_k_2027h1:\n"
        "            require(\n"
        '                k_2027h1["obstacle_collateral_release_sha"] == collateral["release_sha"]\n'
        '                and k_2027h1["base_release_sha"] == collateral["base_release_sha"],\n'
        '                "STABLE_OBSTACLE_K_2027H1_PARENT_RELEASE_CHANGED",\n'
        "            )\n"
        "            require(\n"
        "                not use_2027h1\n"
        '                and (halfyear is None or not dt.date.fromisoformat(halfyear["effective_date"]) <= day'
        ' < dt.date.fromisoformat(halfyear["valid_until"])),\n'
        '                "STABLE_OBSTACLE_K_2027H1_GENERATIONS_OVERLAP",\n'
        "            )\n"
        "            return k_2027h1\n"
        "        if use_2027h1:\n",
    ),
    (
        '    require(not use_2027h1, "STABLE_OBSTACLE_HALFYEAR_2027H1_PARENT_RELEASE_MISSING")\n',
        '    require(not use_2027h1, "STABLE_OBSTACLE_HALFYEAR_2027H1_PARENT_RELEASE_MISSING")\n'
        '    require(not use_k_2027h1, "STABLE_OBSTACLE_K_2027H1_PARENT_RELEASE_MISSING")\n',
    ),
)

FORECAST = (
    (
        "    if version in (serving.OBSTACLE_HALFYEAR_MODEL, serving.OBSTACLE_HALFYEAR_2027H1_MODEL):\n",
        "    if version in (serving.OBSTACLE_HALFYEAR_MODEL, serving.OBSTACLE_HALFYEAR_2027H1_MODEL,\n"
        "                   serving.OBSTACLE_K_2027H1_MODEL):\n",
    ),
    (
        "            serving.obstacle_halfyear_release_path if version == serving.OBSTACLE_HALFYEAR_MODEL\n"
        "            else serving.obstacle_halfyear_2027h1_release_path\n",
        "            serving.obstacle_halfyear_release_path if version == serving.OBSTACLE_HALFYEAR_MODEL\n"
        "            else serving.obstacle_k_2027h1_release_path if version == serving.OBSTACLE_K_2027H1_MODEL\n"
        "            else serving.obstacle_halfyear_2027h1_release_path\n",
    ),
    (
        "    if version == serving.OBSTACLE_HALFYEAR_2027H1_MODEL:\n"
        "        from scripts.stable_rollover221 import o9_release\n",
        "    if version == serving.OBSTACLE_K_2027H1_MODEL:\n"
        "        # 225 J7: O10 = the K foundation + the unchanged v2-v7 chain; the day's KYI from the morning inputs.\n"
        "        from scripts.stable_obstacle2007 import o10_release\n"
        "\n"
        "        values, proof = o10_release.predict(\n"
        '            ROOT, release, rows, day, cutoff, kyi_member=members.get("KYI"),\n'
        "            directory=serving.obstacle_k_2027h1_release_path(ROOT).parent,\n"
        "        )\n"
        "    elif version == serving.OBSTACLE_HALFYEAR_2027H1_MODEL:\n"
        "        from scripts.stable_rollover221 import o9_release\n",
    ),
)


def apply_edits(text, edits):
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"J7_EDIT_ANCHOR_NOT_UNIQUE: {old[:60]!r}")
        text = text.replace(old, new)
    return text
