"""221 J5: J3 の配線(`j3-wiring.patch`)に X26(v24 の延長)を足す編集。`j5_release patch` がこれで `j5-wiring.patch` を作る。

J3 を当てた 2 ファイルに、次だけを足す(J3 の部分は変えない):
- 振り分け:版名 X26、期間つきの採用記録 `flat-extended-2027h1-active.json`(J3 と同じ検査)と封印つきの停止記録、
  親 v16 の一致、2026 年版との重なりの拒否、H25 と同じ日に重なることの拒否。H25 と同じ位置で X26 を返す。
- 生成:H25 の分岐を X26 にも使う(親 v16 を先に書いてから X26 を書く)。X26 の土台は `v24_extension.predict`。
"""

from __future__ import annotations

SERVING = (
    (
        'OBSTACLE_HALFYEAR_2027H1_MODEL = "jrdb-stable-pl-obstacle-halfyear-2027h1-v9"\n',
        'OBSTACLE_HALFYEAR_2027H1_MODEL = "jrdb-stable-pl-obstacle-halfyear-2027h1-v9"\n'
        '# 221 J5: the July v24 extended over the 2027 first half (no refit; parent v16).\n'
        'FLAT_EXTENDED_2027H1_MODEL = "jrdb-stable-pl-flat-extended-2027h1-v26"\n',
    ),
    (
        "    FLAT_EXPOSURE_SPECIALIST_MODEL, FLAT_HALFYEAR_2027H1_MODEL,\n",
        "    FLAT_EXPOSURE_SPECIALIST_MODEL, FLAT_HALFYEAR_2027H1_MODEL, FLAT_EXTENDED_2027H1_MODEL,\n",
    ),
    (
        "def obstacle_halfyear_2027h1_release_path(root: Path) -> Path:\n",
        "def flat_extended_2027h1_release_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "releases" / FLAT_EXTENDED_2027H1_MODEL / "manifest.json"\n'
        "\n\n"
        "def flat_extended_2027h1_activation_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "flat-extended-2027h1-active.json"\n'
        "\n\n"
        "def flat_extended_2027h1_stop_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "flat-extended-2027h1-stop.json"\n'
        "\n\n"
        "def obstacle_halfyear_2027h1_release_path(root: Path) -> Path:\n",
    ),
    (
        "def obstacle_halfyear_2027h1_activation(root: Path, *, now):\n",
        "def flat_extended_2027h1_activation(root: Path, *, now):\n"
        "    return _halfyear_2027h1_activation(\n"
        "        flat_extended_2027h1_activation_path(root), FLAT_EXTENDED_2027H1_MODEL,\n"
        '        "turf_clock_profile_release_sha", now=now,\n'
        "    )\n"
        "\n\n"
        "def obstacle_halfyear_2027h1_activation(root: Path, *, now):\n",
    ),
    (
        "def obstacle_halfyear_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
        "def flat_extended_2027h1_in_use(root: Path, day: dt.date, *, now):\n"
        "    value = flat_extended_2027h1_activation(root, now=now)\n"
        "    stop = _halfyear_2027h1_stop(flat_extended_2027h1_stop_path(root), value, now=now)\n"
        "    return value, _halfyear_2027h1_in_use(value, stop, day)\n"
        "\n\n"
        "def obstacle_halfyear_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
    ),
    (
        "    halfyear_2027h1, use_halfyear_2027h1 = flat_halfyear_2027h1_in_use(root, day, now=now)\n",
        "    halfyear_2027h1, use_halfyear_2027h1 = flat_halfyear_2027h1_in_use(root, day, now=now)\n"
        "    extended_2027h1, use_extended_2027h1 = flat_extended_2027h1_in_use(root, day, now=now)\n",
    ),
    (
        "            \"STABLE_FLAT_GENERATIONS_OVERLAP\",\n"
        "        )\n"
        "    if use_identity:\n",
        "            \"STABLE_FLAT_GENERATIONS_OVERLAP\",\n"
        "        )\n"
        "    if use_extended_2027h1:\n"
        "        require(\n"
        "            use_turf_clock_profile\n"
        "            and extended_2027h1[\"turf_clock_profile_release_sha\"] == turf_clock_profile[\"release_sha\"]\n"
        "            and extended_2027h1[\"base_release_sha\"] == turf_clock_profile[\"base_release_sha\"],\n"
        "            \"STABLE_FLAT_EXTENDED_2027H1_PARENT_RELEASE_CHANGED\",\n"
        "        )\n"
        "        require(\n"
        "            not (use_flat_annual or use_flat_peer or use_flat_connection or use_flat_connection_history\n"
        "                 or use_flat_ukc_age or use_turn_specialist or use_exposure_specialist),\n"
        "            \"STABLE_FLAT_GENERATIONS_OVERLAP\",\n"
        "        )\n"
        "        require(not use_halfyear_2027h1, \"STABLE_FLAT_2027H1_RELEASES_OVERLAP\")\n"
        "    if use_identity:\n",
    ),
    (
        "                            if use_halfyear_2027h1:\n"
        "                                return halfyear_2027h1\n",
        "                            if use_halfyear_2027h1:\n"
        "                                return halfyear_2027h1\n"
        "                            if use_extended_2027h1:\n"
        "                                return extended_2027h1\n",
    ),
)

FORECAST = (
    (
        '    if selected and selected["model_version"] == serving.FLAT_HALFYEAR_2027H1_MODEL:\n'
        "        # 221 J3: the parent v16 is written first, so a failure of H25 leaves v16 in place.\n"
        "        from scripts.stable_rollover221 import h25_release\n"
        "\n",
        '    if selected and selected["model_version"] in (\n'
        "        serving.FLAT_HALFYEAR_2027H1_MODEL, serving.FLAT_EXTENDED_2027H1_MODEL,\n"
        "    ):\n"
        "        # 221 J3/J5: the parent v16 is written first, so a failure of H25/X26 leaves v16 in place.\n"
        '        if selected["model_version"] == serving.FLAT_EXTENDED_2027H1_MODEL:\n'
        "            from scripts.stable_rollover221 import v24_extension as release_module\n"
        "\n"
        "            location = serving.flat_extended_2027h1_release_path(ROOT).parent\n"
        "        else:\n"
        "            from scripts.stable_rollover221 import h25_release as release_module\n"
        "\n"
        "            location = serving.flat_halfyear_2027h1_release_path(ROOT).parent\n"
        "\n",
    ),
    (
        "        record, folder = h25_release.load(\n"
        "            ROOT, selected, stock, folder=serving.flat_halfyear_2027h1_release_path(ROOT).parent,\n"
        "        )\n",
        "        record, folder = release_module.load(ROOT, selected, stock, folder=location)\n",
    ),
    (
        '            extra["folder"] = annual_folder\n'
        "        else:\n",
        '            extra["folder"] = annual_folder\n'
        '        elif annual["model"] == serving.FLAT_EXTENDED_2027H1_MODEL:\n'
        "            from scripts.stable_rollover221 import v24_extension as foundation\n"
        "\n"
        '            morning.require(annual_folder is not None, "STABLE_FLAT_EXTENDED_2027H1_FOLDER_MISSING")\n'
        "            extra.update(\n"
        '                folder=annual_folder, ukc_member=members["UKC"], bac_member=members["BAC"],\n'
        '                form_archive_sha=history_release["release_sha"],\n'
        "            )\n"
        "        else:\n",
    ),
)


def apply_edits(text, edits):
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"J5_EDIT_ANCHOR: {old[:60]!r}")
        text = text.replace(old, new)
    return text
