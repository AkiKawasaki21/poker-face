"""The checks behind the paper must be able to fail."""
import json

import pytest

from stage7 import numbers, paper
from stage7.checks import plain, running_text, typed_numbers, who_did_what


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
def test_the_paper_still_fits_with_a_longer_introduction(words, tmp_path):
    assert paper.pages(paper.build(tmp_path / "long.pdf", introduction=words)) <= 8


def test_an_introduction_of_bullet_points_or_with_typed_figures_is_noticed():
    assert running_text("// 12 notes\n\nWe ask two questions @liu2026.\n") == (5, [])
    assert running_text("- a point\n  that goes on\n- another")[1] == ["- a point", "- another"]
    assert running_text("The score was 59% there.")[1] == ["59%"]


def test_who_did_what_has_to_be_told_as_it_was():
    right = ("Aleksa Vujosevic directed this project. He picked the question, decided at every stop whether to go on, and decided when to publish. "
             "Claude, an AI model, did the work under his direction. It suggested questions to choose from, wrote the plan, the code and the drafts of the paper.")
    assert who_did_what(right)
    for part in ("directed this project", "picked the question", "decided at every stop", "Claude, an AI model", "suggested questions", "the code", "the drafts of the paper"):
        assert not who_did_what(right.replace(part, "x")), part
    for more in ("The author writes the introduction.", "He wrote the paper's introduction.", "He also wrote the code.", "He chose the question himself and wrote the rules."):
        assert not who_did_what(f"{right} {more}"), more


def test_the_bar_for_a_new_alarm_level_is_the_one_of_the_side_report():
    from stage7 import how_hidden
    assert numbers.WORKS_AGAIN == how_hidden.WORKS_AGAIN


def test_what_the_moves_do_not_share_is_right_network_by_network():
    """The paper works it out from two medians. Here it is measured in every network."""
    import pickle

    import numpy as np
    spreads = []
    for game in ("leduc5", "leduc8"):
        for price in ("0.1", "0.3", "1.0"):
            one = []
            for seed in range(10):
                saved = pickle.loads((numbers.ROOT / f"runs/how_they_hide/B_{game}_better_fixed_{price}_{seed}.pkl").read_bytes())
                moves, moved, squared, _, _ = np.asarray(saved["out"]["fixed"]["change"]).sum(0)
                one.append(np.sqrt(squared / moves - (moved / moves) ** 2))
            spreads.append(np.median(one))
    assert numbers.span(spreads, 1, "") == numbers.text()["how.apart"]
