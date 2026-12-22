"""228 J8: J6 の配線(`j6-wiring.patch`)を当てた 2 ファイルに X28(X27 + 着順で学ぶ補正の段)を足す編集。

`j8_release patch` がこれで `j8-wiring.patch` を作る。J8 のパッチの土台は J6 を当てた後のファイル(J6 の after の sha)。
J5・J6 の部分は変えない。
- 振り分け:版名 X28、期間つきの採用記録 `flat-sk-stage-2027h1-active.json`(J3 と同じ検査・親は X27 の採用記録)と
  封印つきの停止記録。X28 を使うのは、その日に X27 が使われているときだけ(X27 を止めれば X28 も使われず v16 に戻る)。
  X27 の採用記録はそのまま残す(X27 は X28 の親として書かれ続ける)。X28 を止めると X27 に戻る。
- 生成:X28 の日は、まず J6 の道(v16 → X27)をそのまま走らせ、その間に X27 が木に渡した行を受け取り、
  書かれた X27 の予測に段を足して X28 を書く(`x28_release.publish_through`)。X28 が失敗しても v16 と X27 は残る。
"""

from __future__ import annotations

SERVING = (
    (
        'FLAT_SK_2027H1_MODEL = "jrdb-stable-pl-flat-sk-2027h1-v27"\n',
        'FLAT_SK_2027H1_MODEL = "jrdb-stable-pl-flat-sk-2027h1-v27"\n'
        "# 228 J8: X27's displayed values plus the second stage fitted on finish order (parent X27; X27 keeps running).\n"
        'FLAT_SK_STAGE_2027H1_MODEL = "jrdb-stable-pl-flat-sk-stage-2027h1-v28"\n',
    ),
    (
        "    FLAT_SK_2027H1_MODEL,\n",
        "    FLAT_SK_2027H1_MODEL, FLAT_SK_STAGE_2027H1_MODEL,\n",
    ),
    (
        "def flat_extended_2027h1_release_path(root: Path) -> Path:\n",
        "def flat_sk_stage_2027h1_release_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "releases" / FLAT_SK_STAGE_2027H1_MODEL / "manifest.json"\n'
        "\n\n"
        "def flat_sk_stage_2027h1_activation_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "flat-sk-stage-2027h1-active.json"\n'
        "\n\n"
        "def flat_sk_stage_2027h1_stop_path(root: Path) -> Path:\n"
        '    return artifact_root(root) / "flat-sk-stage-2027h1-stop.json"\n'
        "\n\n"
        "def flat_extended_2027h1_release_path(root: Path) -> Path:\n",
    ),
    (
        "def flat_extended_2027h1_activation(root: Path, *, now):\n",
        "def flat_sk_stage_2027h1_activation(root: Path, *, now):\n"
        "    return _halfyear_2027h1_activation(\n"
        "        flat_sk_stage_2027h1_activation_path(root), FLAT_SK_STAGE_2027H1_MODEL,\n"
        '        "flat_sk_2027h1_release_sha", now=now,\n'
        "    )\n"
        "\n\n"
        "def flat_extended_2027h1_activation(root: Path, *, now):\n",
    ),
    (
        "def flat_extended_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
        "def flat_sk_stage_2027h1_in_use(root: Path, day: dt.date, *, now):\n"
        "    value = flat_sk_stage_2027h1_activation(root, now=now)\n"
        "    stop = _halfyear_2027h1_stop(flat_sk_stage_2027h1_stop_path(root), value, now=now)\n"
        "    return value, _halfyear_2027h1_in_use(value, stop, day)\n"
        "\n\n"
        "def flat_extended_2027h1_in_use(root: Path, day: dt.date, *, now):\n",
    ),
    (
        "    sk_2027h1, use_sk_2027h1 = flat_sk_2027h1_in_use(root, day, now=now)\n",
        "    sk_2027h1, use_sk_2027h1 = flat_sk_2027h1_in_use(root, day, now=now)\n"
        "    sk_stage_2027h1, use_sk_stage_2027h1 = flat_sk_stage_2027h1_in_use(root, day, now=now)\n"
        "    # 228 J8: X28 stands on X27's forecast of the same day; without X27 in use it is not used either.\n"
        "    use_sk_stage_2027h1 = use_sk_stage_2027h1 and use_sk_2027h1\n",
    ),
    (
        "        require(not (use_halfyear_2027h1 or use_extended_2027h1), \"STABLE_FLAT_2027H1_RELEASES_OVERLAP\")\n"
        "    if use_identity:\n",
        "        require(not (use_halfyear_2027h1 or use_extended_2027h1), \"STABLE_FLAT_2027H1_RELEASES_OVERLAP\")\n"
        "    if use_sk_stage_2027h1:\n"
        "        require(\n"
        "            sk_stage_2027h1[\"flat_sk_2027h1_release_sha\"] == sk_2027h1[\"release_sha\"]\n"
        "            and sk_stage_2027h1[\"base_release_sha\"] == sk_2027h1[\"base_release_sha\"],\n"
        "            \"STABLE_FLAT_SK_STAGE_2027H1_PARENT_RELEASE_CHANGED\",\n"
        "        )\n"
        "    if use_identity:\n",
    ),
    (
        "                            if use_sk_2027h1:\n"
        "                                return sk_2027h1\n",
        "                            if use_sk_stage_2027h1:\n"
        "                                return sk_stage_2027h1\n"
        "                            if use_sk_2027h1:\n"
        "                                return sk_2027h1\n",
    ),
)

FORECAST = (
    (
        '    if selected and selected["model_version"] in (\n'
        "        serving.FLAT_HALFYEAR_2027H1_MODEL, serving.FLAT_EXTENDED_2027H1_MODEL, serving.FLAT_SK_2027H1_MODEL,\n"
        "    ):\n",
        '    if selected and selected["model_version"] == serving.FLAT_SK_STAGE_2027H1_MODEL:\n'
        "        # 228 J8: X28 stands on X27's written forecast. The J6 path below writes v16 and then X27 first,\n"
        "        # so a failure of X28 leaves both in place.\n"
        "        from scripts.stable_base2007 import x28_release\n"
        "\n"
        "        sk_parent = serving.flat_sk_2027h1_activation(ROOT, now=now)\n"
        "        morning.require(\n"
        "            sk_parent is not None\n"
        '            and selected["flat_sk_2027h1_release_sha"] == sk_parent["release_sha"]\n'
        '            and selected["base_release_sha"] == sk_parent["base_release_sha"],\n'
        '            "STABLE_FLAT_SK_STAGE_2027H1_PARENT_RELEASE_CHANGED",\n'
        "        )\n"
        "        return x28_release.publish_through(\n"
        "            lambda: _publish_flat(\n"
        "                day, rows, posts, declared, members, cutoff, now, clock,\n"
        "                stage_refined=stage_refined, runs=runs, selected_override=sk_parent,\n"
        "            ),\n"
        "            ROOT, selected, sk_parent, day, cutoff, clock=clock,\n"
        "            folder=serving.flat_sk_stage_2027h1_release_path(ROOT).parent,\n"
        "            parent_folder=serving.flat_sk_2027h1_release_path(ROOT).parent,\n"
        "        )\n"
        '    if selected and selected["model_version"] in (\n'
        "        serving.FLAT_HALFYEAR_2027H1_MODEL, serving.FLAT_EXTENDED_2027H1_MODEL, serving.FLAT_SK_2027H1_MODEL,\n"
        "    ):\n",
    ),
)


def apply_edits(text, edits):
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"J8_EDIT_ANCHOR: {old[:60]!r}")
        text = text.replace(old, new)
    return text
