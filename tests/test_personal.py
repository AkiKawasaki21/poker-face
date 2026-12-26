"""Whatever points to a person has to be found before anything is published."""
import subprocess

import pytest

from stage7 import personal


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.name", "Somebody")
    git("config", "user.email", "12345678+Somebody@users.noreply.github.com")

    def commit(name, text, *more):
        (tmp_path / name).write_text(text)
        git("add", "-A")
        git(*more, "commit", "-q", "-m", "a step")
    return tmp_path, commit


def test_nothing_but_the_commits_themselves_in_an_empty_project(repo):
    root, commit = repo
    commit("a.md", "Cards and chips, see someone@example.org.")
    assert personal.found(root) == {"number of the GitHub account", "days, hours and time zone of the work"}
    assert personal.addresses(root) == {"12345678+Somebody@users.noreply.github.com"}


def test_what_was_deleted_is_still_in_the_history(repo):
    root, commit = repo
    commit("a.md", "Runs in /Users/somebody/cards. Write to private.person@mail.test.")
    commit("a.md", "Runs anywhere.")
    assert "folders on the computer" in personal.found(root)
    assert "private.person@mail.test" in personal.addresses(root)


def test_the_people_of_a_commit_count(repo):
    root, commit = repo
    commit("a.md", "x", "-c", "user.email=old.address@mail.test")
    commit("a.md", "y")
    assert "old.address@mail.test" in personal.addresses(root)


@pytest.mark.parametrize("line", ["ghp_" + "a1B2" * 9, "-----BEGIN RSA PRIVATE " + "KEY-----", 'api_key = "' + "x7" * 12 + '"', "sk-" + "ab12" * 8])
def test_passwords_and_keys_are_found_even_after_they_were_deleted(repo, line):
    root, commit = repo
    commit("a.md", line)
    commit("a.md", "nothing here")
    assert "password or key" in personal.found(root)


def test_what_should_not_be_there_is_not_excused_by_saying_it_was_not_found():
    told = (personal.ROOT / "RELEASE.md").read_text()
    for kind in ("folders on the computer", "phone number or street", "password or key"):
        assert kind not in personal.found() and personal.KINDS[kind] not in told


def test_files_that_are_not_committed_yet_count(repo):
    root, commit = repo
    commit("a.md", "x")
    (root / "new.txt").write_text("my MacBook")
    assert "the computer" in personal.found(root)
