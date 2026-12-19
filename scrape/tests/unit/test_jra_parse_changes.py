"""176 T052: 変更情報(accessI)の解析."""

from __future__ import annotations

import datetime

import pytest

from horseracing_scrape.jra.parse.changes import parse_changes
from horseracing_scrape.models import ParseError
from tests.jra_fixtures import JST, jra_text

D = datetime.date(2026, 11, 1)


def test_changes_tokyo_20261101():
    changes = parse_changes(jra_text("changes_20261101.sjis.html"), expected_date=D)
    by_race = {(c.race_id, c.kind): c for c in changes}
    c4 = by_race[("202605041104", "cancel")]
    assert (c4.horse_number, c4.horse_name) == (5, "サルサベガ")
    c6 = by_race[("202605041106", "cancel")]
    assert (c6.horse_number, c6.horse_name) == (13, "ソリッドベーシス")
    p10 = by_race[("202605041110", "post_time")]
    assert p10.old_post_time == datetime.datetime(2026, 11, 1, 15, 0, tzinfo=JST)
    assert p10.new_post_time == datetime.datetime(2026, 11, 1, 15, 1, tzinfo=JST)
    assert all(c.race_id.startswith("2026") for c in changes)


def test_stale_page_is_refused():
    with pytest.raises(ParseError):
        parse_changes(
            jra_text("changes_20261101.sjis.html"), expected_date=datetime.date(2026, 11, 8)
        )


def test_page_without_changes_is_an_empty_tuple():
    html = (
        "<html><body><p>11月1日（日曜）　開催情報</p><div class='kaisai_list_unit'><table><caption>4回東京11日"
        "</caption><tbody><tr><th>1</th><td></td></tr></tbody></table></div></body></html>"
    )
    assert parse_changes(html, expected_date=D) == ()


def test_jockey_change_formats():
    base = (
        "<html><body><p>11月1日（日曜）　開催情報</p><div class='kaisai_list_unit'><table>"
        "<caption>4回東京11日</caption><tbody>"
    )
    row = "<tr class='change'><th>3</th><td><dl><dt>騎手変更</dt><dd>7番 テスト馬 戸崎 圭太 → 横山 武史</dd></dl></td></tr>"
    changes = parse_changes(base + row + "</tbody></table></div></body></html>", expected_date=D)
    assert len(changes) == 1
    c = changes[0]
    assert (c.race_id, c.kind, c.horse_number) == ("202605041103", "jockey", 7)
    assert c.old_jockey_name == "戸崎 圭太" and c.new_jockey_name == "横山 武史"
    row2 = "<tr class='change'><th>3</th><td><dl><dt>騎手変更</dt><dd>7番 テスト馬 なぞ</dd></dl></td></tr>"
    with pytest.raises(ParseError):
        parse_changes(base + row2 + "</tbody></table></div></body></html>", expected_date=D)


@pytest.mark.parametrize(
    ("replacement_html", "new_jockey"),
    [
        ("<span>☆</span>田山 旺佑（53.0kg）<span>に変更</span>", "田山 旺佑"),
        ("<span>未定</span>", None),
    ],
)
def test_jockey_change_with_allowance_and_weights_without_horse_name(
    replacement_html, new_jockey
):
    html = (
        "<p>11月23日（月曜） 開催情報</p><div class='kaisai_list_unit'><table>"
        "<caption>3回福島6日</caption><tbody><tr><th>2</th><td><dl><dt>騎手変更</dt>"
        "<dd>15番 <span>▲</span>和田 陽希（51.0kg）<span>から</span><br>"
        f"{replacement_html}</dd>"
        "</dl></td></tr></tbody></table></div>"
    )
    change, = parse_changes(html, expected_date=datetime.date(2026, 11, 23))
    assert (change.race_id, change.horse_number, change.horse_name) == ("202603030602", 15, None)
    assert change.kind == "jockey"
    assert (change.old_jockey_name, change.new_jockey_name) == ("和田 陽希", new_jockey)


def test_multiple_weighted_jockey_changes_in_one_detail():
    html = (
        "<p>11月1日（日曜） 開催情報</p><div class='kaisai_list_unit'><table>"
        "<caption>4回東京11日</caption><tbody><tr><th>11</th><td><dl><dt>騎手変更</dt>"
        "<dd>5番 斎藤 新（58.0kg）<span>から</span><br>"
        "秋山 稔樹（58.0kg）<span>に変更</span><br>"
        "11番 西塚 洸二（58.0kg）<span>から</span><br>"
        "今村 聖奈（58.0kg）<span>に変更</span><br>"
        "12番 斎藤 新（56.0kg）<span>から</span>未定"
        "</dd></dl></td></tr></tbody></table></div>"
    )
    assert [(c.horse_number, c.new_jockey_name) for c in parse_changes(html, expected_date=D)] == [
        (5, "秋山 稔樹"), (11, "今村 聖奈"), (12, None)
    ]
