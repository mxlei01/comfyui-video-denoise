"""Test the scripts of the release workflow, which otherwise run only when a release is published.

The release check in ``.github/workflows/release.yaml`` decides whether a published GitHub release goes on to PyPI,
where its files can never be replaced, and a hand run of the workflow skips it. These tests run that script, as the
workflow gives it, against releases it must refuse and ones it must let through, each in a throwaway git repository.
They also check that every script in the workflow compiles, that the copies of a script under one step name agree,
that the workflow pins uv and the actions as the CI workflow does, that its upload does not skip files PyPI holds,
and that it installs twine from wheels with ``--require-hashes``, from a hashed list that holds the pins of its input.

"""

import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Literal, NamedTuple

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
RELEASE = WORKFLOWS / "release.yaml"
REQUIREMENTS = WORKFLOWS.parent / "requirements"  # the hashed list twine installs from, and its input
CHECK = "Check the release, its tag and its commit"
DRY_RUN = "Say what a release of this commit needs"

# The workflows are not in a release's files, so tests run against an installed wheel skip these.
pytestmark = pytest.mark.skipif(not RELEASE.is_file(), reason="needs the repository's .github/workflows")


def _scripts(workflow: Path) -> list[tuple[str, str]]:
    """Return the Python scripts that a workflow's steps feed to Python as ``<<'PY'`` heredocs, with their step names.

    A script belongs to the last ``- name:`` above it; a step that starts with ``- uses:`` has no name.

    """
    scripts: list[tuple[str, str]] = []
    name = ""
    body: list[str] | None = None
    for line in workflow.read_text().splitlines():
        if body is not None:
            if line.strip() == "PY":
                scripts.append((name, textwrap.dedent("\n".join(body)) + "\n"))
                body = None
            else:
                body.append(line)
        elif match := re.match(r"\s*- (?:name: (.*)|uses: )", line):
            name = match[1] or ""
        elif line.rstrip().endswith("<<'PY'"):
            body = []
    assert body is None, f"a heredoc in {workflow.name} has no closing PY line"
    return scripts


def _script(name: str) -> str:
    """Return the script of the release workflow's step with this name."""
    [script] = {script for step, script in _scripts(RELEASE) if step == name}
    return script


def test_every_script_compiles_and_copies_agree() -> None:
    """Check that each script of the release workflow compiles, and that steps with one name run the same script."""
    by_name: dict[str, set[str]] = {}
    for name, script in _scripts(RELEASE):
        compile(script, f"{RELEASE.name}: {name}", "exec")
        by_name.setdefault(name, set()).add(script)
    assert {CHECK, DRY_RUN, "Compare the files with the recorded ones", "Check the release is still there"} <= set(
        by_name
    )
    assert {name: len(scripts) for name, scripts in by_name.items() if len(scripts) > 1} == {}


def _pins(workflow: Path) -> dict[str, set[str]]:
    """Map each action a workflow uses to the commits it is pinned to; every use must name a commit and its version."""
    pins: dict[str, set[str]] = {}
    for line in workflow.read_text().splitlines():
        if match := re.search(r"uses: ([^@\s]+)@(\S+)(.*)", line):
            action, ref, comment = match.groups()
            assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{workflow.name}: {action} is not pinned by commit"
            assert re.fullmatch(r"\s+# v[0-9.]+", comment), f"{workflow.name}: {action} has no version comment"
            pins.setdefault(action, set()).add(ref)
    return pins


def test_release_pins_uv_and_the_actions_as_ci_does() -> None:
    """Check that the release builds with the uv that CI checks with, and runs the same commit of each action."""
    ci, release = WORKFLOWS / "ci.yml", RELEASE
    for setting in ("version", "checksum"):  # setup-uv's, the only quoted values of these names
        pattern = re.compile(rf'^\s+{setting}: "([^"]+)"$', re.MULTILINE)
        values = {path.name: set(pattern.findall(path.read_text())) for path in (ci, release)}
        assert len(values[ci.name]) == 1, values
        assert values[release.name] == values[ci.name], values
    ci_pins, release_pins = _pins(ci), _pins(release)
    assert all(len(commits) == 1 for commits in (*ci_pins.values(), *release_pins.values()))
    assert {action: release_pins[action] for action in ci_pins.keys() & release_pins.keys()} == {
        action: ci_pins[action] for action in ci_pins.keys() & release_pins.keys()
    }


def test_upload_does_not_skip_files_pypi_holds() -> None:
    """Check that the upload to PyPI does not pass ``skip-existing``, so that a re-run fails on a file that differs.

    PyPI already answers success for a file it holds with the same name and hashes, so a re-run after a partial upload
    works without the setting. With it, twine skips any file whose name PyPI lists, without comparing hashes, and
    takes PyPI's refusal of a different file under a name it holds ("File already exists") for a skip: the setting
    would only turn that refusal into a silent success.

    """
    text = RELEASE.read_text()
    assert "uses: pypa/gh-action-pypi-publish@" in text
    code = [line.split("#", 1)[0] for line in text.splitlines()]  # comments aside
    assert [line for line in code if re.search(r"(?i)skip[-_]existing", line)] == []


def _hashed_requirements(path: Path) -> dict[str, tuple[Requirement, list[str]]]:
    """Return the requirements of a pip requirements file by normalised name, each with the hashes given for it.

    A line that ends in a backslash is joined with the next, as pip joins them, and comments are left out. A file that
    names a package twice, as a list resolved differently for two platforms can, is refused: the checks made on what
    this returns would see only the last of the two.

    """
    requirements: dict[str, tuple[Requirement, list[str]]] = {}
    for physical in path.read_text().replace("\\\n", " ").splitlines():
        line = re.sub(r"(?:^|\s)#.*", "", physical).strip()
        if line:
            text, *hashes = line.split(" --hash=")
            requirement = Requirement(text)
            name = canonicalize_name(requirement.name)
            assert name not in requirements, f"{path.name} names {name} twice"
            requirements[name] = (requirement, [h.strip() for h in hashes])
    return requirements


def test_twine_list_holds_the_pins_of_its_input_with_hashes() -> None:
    """Check the hashed list the release installs twine from against ``twine.in``, from which it is written.

    ``make release-requirements`` writes the list. It must hold each pin of the input at that version, and pin every
    requirement (``==``) with sha256 hashes, since pip's ``--require-hashes`` refuses a requirement without one.

    """
    pins = _hashed_requirements(REQUIREMENTS / "twine.in")
    listed = _hashed_requirements(REQUIREMENTS / "twine.txt")
    assert pins
    for name, (pin, _) in pins.items():
        assert re.fullmatch(r"==\S+", str(pin.specifier)), f"twine.in does not pin {name}: {pin}"
        assert name in listed, f"twine.txt lacks {name}, which twine.in pins"
        assert str(listed[name][0].specifier) == str(pin.specifier), f"twine.txt has {listed[name][0]}, not {pin}"
    for name, (requirement, hashes) in listed.items():
        assert re.fullmatch(r"==\S+", str(requirement.specifier)), f"twine.txt does not pin {name}: {requirement}"
        assert hashes, f"twine.txt gives no hash for {name}"
        assert all(re.fullmatch(r"sha256:[0-9a-f]{64}", h) for h in hashes), f"twine.txt: {name} --hash={hashes}"


def test_release_installs_twine_from_the_list_with_hashes() -> None:
    """Check that the release installs twine with pip from the hashed list, with ``--require-hashes``, wheels only.

    A source distribution would run its build code in the job that checks the files.

    """
    lines = RELEASE.read_text().replace("\\\n", " ").splitlines()  # a command's lines joined, as the shell joins them
    [install] = [line for line in lines if "-r .github/requirements/twine.txt" in line]
    assert re.search(r'/pip"? install ', install), install
    words = install.split()
    assert "--require-hashes" in words, install
    assert "--only-binary" in words, install
    assert words[words.index("--only-binary") + 1] == ":all:", install


_GIT = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def _git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` without the user's or the system's git configuration; return its output."""
    env = {**os.environ, **_GIT}
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env).stdout


Head = Literal["master", "elsewhere", "merge", "merged"]  # which commit a tag names: see _repository


def _repository(path: Path, version: str, changelog: str, *, head: Head = "master") -> str:
    """Make a repository whose HEAD has this version and changelog, with an ``origin/master``; return HEAD's commit.

    ``head`` says which commit HEAD is: ``"master"``, the one ``origin/master`` names; ``"elsewhere"``, a commit after
    it; ``"merge"``, the one ``origin/master`` names, here a merge commit (``--no-ff``) of a branch whose commit has the
    version; ``"merged"``, that branch's commit, which master has only through the merge.

    """
    path.mkdir()
    _git(path, "init", "-q")
    if head in {"merge", "merged"}:
        _git(path, "commit", "-q", "--allow-empty", "-m", "Start")
        _git(path, "checkout", "-q", "-b", "release")
    (path / "pyproject.toml").write_text(f'[project]\nname = "comfyui-video-denoise"\nversion = "{version}"\n')
    (path / "CHANGELOG.md").write_text(f"# Changelog\n\n{changelog}\n\n- A change.\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "Release")
    if head in {"merge", "merged"}:
        _git(path, "checkout", "-q", "-")
        _git(path, "merge", "-q", "--no-ff", "--no-edit", "-m", "Merge the release branch", "release")
    _git(path, "update-ref", "refs/remotes/origin/master", "HEAD")
    if head == "elsewhere":
        (path / "other.txt").write_text("elsewhere\n")
        _git(path, "add", "-A")
        _git(path, "commit", "-q", "-m", "Elsewhere")
    elif head == "merged":
        _git(path, "checkout", "-q", "release")
    return _git(path, "rev-parse", "HEAD").strip()


RELEASED = "## Unreleased\n\n## 0.1.0 (2026-12-01)"


class Case(NamedTuple):
    """A published release, the commit its tag names, and what the release check says about it."""

    says: str
    refused: bool = True
    advises: str = ""  # what a refusal's second line, the remedy, must hold
    tag: str = "v0.1.0"
    prerelease: bool = False
    # The release's or the run's other values that differ from a good release's, such as ("VISIBILITY", "private").
    settings: tuple[tuple[str, str], ...] = ()
    version: str = "0.1.0"
    changelog: str = RELEASED
    head: Head = "master"  # which commit the tag names, as _repository takes it


PRE = "## 0.2.0rc1"  # the changelog of a pre-release
CASES = {
    "release": Case("v0.1.0 is a release of 0.1.0", refused=False),
    "pre-release": Case(
        "v0.2.0rc1 is a pre-release of 0.2.0rc1",
        refused=False,
        tag="v0.2.0rc1",
        prerelease=True,
        version="0.2.0rc1",
        changelog=PRE,
    ),
    "private": Case("This repository is private", settings=(("VISIBILITY", "private"),)),
    "immutable": Case("v0.1.0 is an immutable release", settings=(("IMMUTABLE", "true"),)),
    # The version is known to be one a tag can name by then, so the remedy gives the tag to use.
    "tag-spelling": Case(
        "The tag 'v0.1.0-rc1' is not v<major>",
        advises="publish a new release with the tag v0.1.0rc1, the version pyproject.toml gives at",
        tag="v0.1.0-rc1",
        prerelease=True,
        version="0.1.0rc1",
    ),
    "box-ticked": Case("The pre-release box does not match v0.1.0", prerelease=True),
    "box-clear": Case(
        "The pre-release box does not match v0.2.0rc1", tag="v0.2.0rc1", version="0.2.0rc1", changelog=PRE
    ),
    "no-tag-ref": Case("GitHub started this run with ref ''", settings=(("GITHUB_REF", ""),)),
    "version": Case("The tag v0.1.1 does not name the version that pyproject.toml gives", tag="v0.1.1"),
    # A version no tag can name is refused as such, not with the advice to publish a tag the check refuses.
    "version-spelling": Case("pyproject.toml gives the version '0.1.0.0'", version="0.1.0.0", changelog="## 0.1.0.0"),
    "version-spelling-tag": Case(
        "pyproject.toml gives the version '0.1.0.0'", tag="v0.1.0.0", version="0.1.0.0", changelog="## 0.1.0.0"
    ),
    "unreleased": Case("has no section for 0.1.0", changelog="## Unreleased"),
    "near-heading": Case("has no section for 0.1.0", changelog="## 0.1.0x"),
    "merge-commit": Case("v0.1.0 is a release of 0.1.0", refused=False, head="merge"),
    "merged-from-branch": Case("which is not a commit of master itself", head="merged"),
    "off-master": Case("which is not a commit of master itself", head="elsewhere"),
}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_release_check(tmp_path: Path, case: Case) -> None:
    """Run the release check on a release it must let through or refuse, and check what it says.

    A refusal exits with status 1 and says, on a second line, what to do next.

    """
    head = _repository(tmp_path / "repo", case.version, case.changelog, head=case.head)
    release = {
        "TAG": case.tag,
        "PRERELEASE": str(case.prerelease).lower(),
        "IMMUTABLE": "false",
        "VISIBILITY": "public",
    }
    runner = {"GITHUB_REF": f"refs/tags/{case.tag}", "GITHUB_SHA": head}
    env = {**os.environ, **_GIT, **release, **runner, **dict(case.settings)}
    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=_script(CHECK),
        cwd=tmp_path / "repo",
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if case.refused:
        assert result.returncode == 1
        problem, remedy = result.stderr.strip().split("\n")
        assert case.says in problem
        assert remedy
        assert case.advises in remedy
    else:
        assert (result.returncode, result.stderr) == (0, "")
        assert case.says in result.stdout


@pytest.mark.parametrize(
    ("version", "changelog", "says"),
    [
        (
            "0.1.0",
            RELEASED,
            "::notice::A release of this commit takes the tag v0.1.0, and CHANGELOG.md has its section.",
        ),
        ("0.1.0", "## Unreleased", "::warning::A release of this commit takes the tag v0.1.0, and the release check"),
        ("0.1.0.0", "## 0.1.0.0", "::warning::pyproject.toml's version, '0.1.0.0', is not <major>.<minor>.<patch>"),
    ],
    ids=["section", "no-section", "version-spelling"],
)
def test_dry_run_says_what_a_release_of_its_commit_needs(
    tmp_path: Path, version: str, changelog: str, says: str
) -> None:
    """Check that a hand run says whether a release of its commit would pass the release check's version checks.

    It warns about a version that no tag can name, as the release check refuses one, and otherwise says whether the
    changelog has the version's section.

    """
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "comfyui-video-denoise"\nversion = "{version}"\n')
    (tmp_path / "CHANGELOG.md").write_text(f"# Changelog\n\n{changelog}\n")
    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=_script(DRY_RUN),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert says in result.stdout
