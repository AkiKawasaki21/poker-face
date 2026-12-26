"""The rules are frozen before the networks that give the answer exist."""
import subprocess

import pytest

from pokerface import study
from pokerface.frozen import changed, git, unpushed


@pytest.fixture
def repo(tmp_path):
    """A small project with a copy to push to."""
    here = tmp_path / "project"
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "remote")], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(here)], check=True)
    for k, v in (("user.name", "test"), ("user.email", "test@users.noreply.github.com"), ("commit.gpgsign", "false")):
        git("config", k, v, root=here)
    for name, text in {"pokerface/rule.py": "a yes needs 55%", "scripts/final_test.py": "run", "sealed.json": "[]", "LOG.md": "log",
                       "PLAN.md": "## 1. Question\n\n## 12. Weak points\n\n## 13. Changes\n\nnone"}.items():
        (here / name).parent.mkdir(exist_ok=True, parents=True)
        (here / name).write_text(text)
    git("remote", "add", "origin", str(tmp_path / "remote"), root=here)
    save(here, "rules")
    git("push", "-q", "-u", "origin", "main", root=here)
    return here


def save(here, message):
    git("add", "-A", root=here)
    git("commit", "-q", "-m", message, root=here)
    return git("rev-parse", "HEAD", root=here)


def test_training_waits_until_the_rules_are_committed_and_pushed(repo):
    assert unpushed(repo) == ""
    (repo / "LOG.md").write_text("more")
    assert "uncommitted" in unpushed(repo)
    save(repo, "log")
    assert "Push" in unpushed(repo)
    git("push", "-q", root=repo)
    assert unpushed(repo) == ""


def test_any_later_change_to_the_test_or_its_rules_is_noticed(repo):
    start = git("rev-parse", "HEAD", root=repo)
    (repo / "LOG.md").write_text("trained")
    (repo / "PLAN.md").write_text("## 1. Question\n\n## 12. Weak points\n\n## 13. Changes\n\none more")
    save(repo, "log and the list of changes")
    assert changed(start, root=repo) == []
    (repo / "PLAN.md").write_text("## 1. Another question\n\n## 12. Weak points\n\n## 13. Changes\n\none more")
    save(repo, "plan")
    assert changed(start, root=repo) == ["PLAN.md, sections 1 to 12"]
    (repo / "pokerface/rule.py").write_text("a yes needs 51%")
    end = save(repo, "rule")
    assert changed(start, end, root=repo) == ["pokerface/rule.py", "PLAN.md, sections 1 to 12"]


def test_nothing_opens_a_new_network_before_the_final_test():
    for kind, name in study.REAL.new_jobs:
        with pytest.raises(PermissionError):
            study.load(kind, name, study.REAL.new_seeds[0])
        with pytest.raises(PermissionError):
            study.measure(study.REAL, "open", kind, name, study.REAL.new_seeds[-1])


def test_new_networks_are_only_measured_in_the_final_test(monkeypatch, tmp_path):
    jobs = []

    class Pool:
        def __init__(self, workers): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def map(self, f, todo):
            jobs.extend(todo)
            return [((kind, name, seed), {}) for _, _, kind, name, seed, *_ in todo]

    monkeypatch.setattr(study, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(study, "RUNS", tmp_path)
    first = 10 * (8 + 2 + 1)
    out = study.run(study.REAL, "open", 1, progress=lambda *a, **k: None)
    assert len(jobs) == first and not {j[4] for j in jobs} & set(study.REAL.new_seeds) and all(len(k) == 2 for k in out)
    jobs.clear()
    out = study.run(study.REAL, "final", 1, progress=lambda *a, **k: None)
    assert len(jobs) == first + 40 and {k for k in out if len(k) == 3} == {(k, n, "new") for k in "AB" for n in ("leduc5", "leduc8")}
    assert not set(study.REAL.seeds) & set(study.REAL.new_seeds) and not set(study.REHEARSAL.seeds) & set(study.REHEARSAL.new_seeds)
