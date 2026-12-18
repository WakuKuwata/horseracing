"""224 J6: J5 の配線(`j5-wiring.patch`)を当てた 2 ファイルに X27(S+K の木の版)を足す編集。

`j6_release patch` がこれで `j6-wiring.patch` を作る。J6 のパッチの土台は J5 を当てた後のファイル(J5 の after の sha)。
1 月に J5 が入った状態から、206 の張り替えで J6 へ移す。J5 の部分は変えない。
- 振り分け:版名 X27、期間つきの採用記録 `flat-sk-2027h1-active.json`(J3 と同じ検査)と封印つきの停止記録、
  親 v16 の一致、2026 年版との重なりの拒否、H25・X26 と同じ日に重なることの拒否。X26 と同じ位置で X27 を返す。
  X26 から X27 への切り替えは、X26 の停止記録(その日から)と X27 の採用記録(同じ日から)で行う。
- 生成:X26 の分岐を X27 にも使う(親 v16 を先に書いてから X27 を書く)。X27 の土台は `x27_release.predict`。
  朝の KYI は生成の朝の材料、後の日の確定版 SED は本番の form と同じ `_recent` から渡す(X27 が来歴の sha と照らす)。
"""

from __future__ import annotations

SERVING = (
    (
        'FLAT_EXTENDED_2027H1_MODEL = "jrdb-stable-pl-flat-extended-2027h1-v26"\n',
        'FLAT_EXTENDED_2027H1_MODEL = "jrdb-stable-pl-flat-extended-2027h1-v26"\n'
        '# 224 J6: X26 with its four foundation trees refitted with S+K (parent v16; switched in after X26 stops).\n'
        'FLAT_SK_2027H1_MODEL = "jrdb-stable-pl-flat-sk-2027h1-v27"\n',
    ),
    (
        "    FLAT_EXPOSURE_SPECIALIST_MODEL, FLAT_HALFYEAR_2027H1_MODEL, FLAT_EXTENDED_2027H1_MODEL,\n",
        "    FLAT_EXPOSURE_SPECIALIST_MODEL, FLAT_HALFYEAR_2027H1_MODEL, FLAT_EXTENDED_2027H1_MODEL,\n"
        "    FLAT_SK_2027H1_MODEL,\n",
    ),
    (
        "def flat_extended_2027h1_release_path(root: Path) -> Path:\n",
        "def flat_sk_2027h1_release_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "releases" / FLAT_SK_2027H1_MODEL / "manifest.json"\n'
        "\n\n"
        "def flat_sk_2027h1_activation_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "flat-sk-2027h1-active.json"\n'
        "\n\n"
        "def flat_sk_2027h1_stop_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "flat-sk-2027h1-stop.json"\n'
        "\n\n"
        "def flat_extended_2027h1_release_path(root: Path) -> Path:\n",
    ),
    (
        "def flat_extended_2027h1_activation(root: Path, *, now):\n",
        "def flat_sk_2027h1_activation(root: Path, *, now):\n"
        "    return _halfyear_2027h1_activation(\n"
        "        flat_sk_2027h1_activation_path(root), FLAT_SK_2027H1_MODEL,\n"
        '        "turf_clock_profile_release_sha", now=now,\n'
        "    )\n"
        "\n\n"
        "def flat_extended_2027h1_activation(root: Path, *, now):\n",
    ),
    (
        "def flat_extended_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
        "def flat_sk_2027h1_in_use(root: Path, day: dt.date, *, now):\n"
        "    value = flat_sk_2027h1_activation(root, now=now)\n"
        "    stop = _halfyear_2027h1_stop(flat_sk_2027h1_stop_path(root), value, now=now)\n"
        "    return value, _halfyear_2027h1_in_use(value, stop, day)\n"
        "\n\n"
        "def flat_extended_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
    ),
    (
        "    extended_2027h1, use_extended_2027h1 = flat_extended_2027h1_in_use(root, day, now=now)\n",
        "    extended_2027h1, use_extended_2027h1 = flat_extended_2027h1_in_use(root, day, now=now)\n"
        "    sk_2027h1, use_sk_2027h1 = flat_sk_2027h1_in_use(root, day, now=now)\n",
    ),
    (
        "        require(not use_halfyear_2027h1, \"STABLE_FLAT_2027H1_RELEASES_OVERLAP\")\n"
        "    if use_identity:\n",
        "        require(not use_halfyear_2027h1, \"STABLE_FLAT_2027H1_RELEASES_OVERLAP\")\n"
        "    if use_sk_2027h1:\n"
        "        require(\n"
        "            use_turf_clock_profile\n"
        "            and sk_2027h1[\"turf_clock_profile_release_sha\"] == turf_clock_profile[\"release_sha\"]\n"
        "            and sk_2027h1[\"base_release_sha\"] == turf_clock_profile[\"base_release_sha\"],\n"
        "            \"STABLE_FLAT_SK_2027H1_PARENT_RELEASE_CHANGED\",\n"
        "        )\n"
        "        require(\n"
        "            not (use_flat_annual or use_flat_peer or use_flat_connection or use_flat_connection_history\n"
        "                 or use_flat_ukc_age or use_turn_specialist or use_exposure_specialist),\n"
        "            \"STABLE_FLAT_GENERATIONS_OVERLAP\",\n"
        "        )\n"
        "        require(not (use_halfyear_2027h1 or use_extended_2027h1), \"STABLE_FLAT_2027H1_RELEASES_OVERLAP\")\n"
        "    if use_identity:\n",
    ),
    (
        "                            if use_extended_2027h1:\n"
        "                                return extended_2027h1\n",
        "                            if use_extended_2027h1:\n"
        "                                return extended_2027h1\n"
        "                            if use_sk_2027h1:\n"
        "                                return sk_2027h1\n",
    ),
)

FORECAST = (
    (
        '    if selected and selected["model_version"] in (\n'
        "        serving.FLAT_HALFYEAR_2027H1_MODEL, serving.FLAT_EXTENDED_2027H1_MODEL,\n"
        "    ):\n",
        '    if selected and selected["model_version"] in (\n'
        "        serving.FLAT_HALFYEAR_2027H1_MODEL, serving.FLAT_EXTENDED_2027H1_MODEL, serving.FLAT_SK_2027H1_MODEL,\n"
        "    ):\n",
    ),
    (
        '        if selected["model_version"] == serving.FLAT_EXTENDED_2027H1_MODEL:\n'
        "            from scripts.stable_rollover221 import v24_extension as release_module\n",
        '        if selected["model_version"] == serving.FLAT_SK_2027H1_MODEL:\n'
        "            # 224 J6: X27 stands on the installed X26 folder (its record names X26's release_sha).\n"
        "            from scripts.stable_base2007 import x27_release as release_module\n"
        "\n"
        "            location = serving.flat_sk_2027h1_release_path(ROOT).parent\n"
        '        elif selected["model_version"] == serving.FLAT_EXTENDED_2027H1_MODEL:\n'
        "            from scripts.stable_rollover221 import v24_extension as release_module\n",
    ),
    (
        "        record, folder = release_module.load(ROOT, selected, stock, folder=location)\n",
        "        record, folder = release_module.load(ROOT, selected, stock, folder=location)[:2]\n",
    ),
    (
        '        elif annual["model"] == serving.FLAT_EXTENDED_2027H1_MODEL:\n'
        "            from scripts.stable_rollover221 import v24_extension as foundation\n",
        '        elif annual["model"] == serving.FLAT_SK_2027H1_MODEL:\n'
        "            from scripts.stable_base2007 import x27_release as foundation\n"
        "\n"
        '            morning.require(annual_folder is not None, "STABLE_FLAT_SK_2027H1_FOLDER_MISSING")\n'
        "            extra.update(\n"
        "                folder=annual_folder, parent=serving.turf_clock_profile_activation(ROOT, now=now),\n"
        '                ukc_member=members["UKC"], bac_member=members["BAC"],\n'
        '                form_archive_sha=history_release["release_sha"], kyi_member=members.get("KYI"),\n'
        "                sed_members=[\n"
        "                    member for member in _recent(day - dt.timedelta(days=ability.LAG), cutoff)\n"
        "                    if member.day > HISTORY_END\n"
        "                ],\n"
        "            )\n"
        '        elif annual["model"] == serving.FLAT_EXTENDED_2027H1_MODEL:\n'
        "            from scripts.stable_rollover221 import v24_extension as foundation\n",
    ),
)


def apply_edits(text, edits):
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"J6_EDIT_ANCHOR: {old[:60]!r}")
        text = text.replace(old, new)
    return text
