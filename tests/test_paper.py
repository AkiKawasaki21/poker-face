"""The checks behind the paper must be able to fail."""
import json

import pytest

from stage7 import numbers, paper
from stage7.checks import plain, typed_numbers


def test_a_typed_number_is_found_and_a_number_from_the_script_is_not():
    clean = '#n("A.new") of #w("networks") networks @liu2026, see @fig-main.\n// 12 in a comment\n#link("https://example.org/21"), CC BY 4.0.'
    assert typed_numbers(clean, paper.NOT_TEXT) == []
    assert typed_numbers(clean + " We trained 40 networks.", paper.NOT_TEXT) == ["40"]
    assert typed_numbers(clean + " We trained forty networks.", paper.NOT_TEXT) == ["forty"]


def test_numbers_are_written_the_way_the_paper_shows_them():
    x = {"score": 0.5852, "low": 0.5563, "high": 0.6128}
    assert numbers.score(x) == "59% [56, 61]"
    assert numbers.change({"score": -0.0034, "low": -0.0116, "high": 0.0021}, 1) == "−0.3% [−1.2, +0.2]"
    assert numbers.signed(-0.0001) == "+0"  # never "−0"
    assert numbers.span([84.2, 91.6]) == "84 to 92%" and numbers.span([50.1, 49.9]) == "50%"


def test_a_changed_number_is_noticed(tmp_path, monkeypatch):
    assert paper.numbers_up_to_date()
    changed = json.loads(paper.NUMBERS.read_text())
    changed["text"]["B.new"] = "69% [66, 71]"
    (tmp_path / "numbers.json").write_text(json.dumps(changed, indent=1, ensure_ascii=False))
    monkeypatch.setattr(paper, "NUMBERS", tmp_path / "numbers.json")
    assert not paper.numbers_up_to_date()


def test_only_works_outside_comments_count_as_cited(tmp_path, monkeypatch):
    (tmp_path / "a.typ").write_text("Text @one2024 and @fig-main.\n// not this one: @two2025\n")
    (tmp_path / "b.typ").write_text("- a point @three2026\n")
    monkeypatch.setattr(paper, "SOURCE", tmp_path / "a.typ")
    monkeypatch.setattr(paper, "INTRODUCTION", tmp_path / "b.typ")
    assert paper.cited() == {"one2024", "three2026"}


def test_the_list_of_works_keeps_title_and_year_of_the_source(tmp_path, monkeypatch):
    work = {"url": "https://arxiv.org/abs/2612.36358", "title": 'What Do "Probes" Actually~Detect?', "authors": ["Ni, Bo"], "year": 2026}
    (tmp_path / "references.yml").write_text(paper._entry("ni2026", work) + "\n")
    monkeypatch.setattr(paper, "WORKS", tmp_path / "references.yml")
    listed = paper.references()["ni2026"]
    assert listed["year"] == 2026 and plain(listed["title"]) == plain(work["title"])


@pytest.mark.parametrize("words", [400])
def test_the_paper_still_fits_with_the_authors_introduction(words, tmp_path):
    assert paper.pages(paper.build(tmp_path / "long.pdf", introduction=words)) <= 8
