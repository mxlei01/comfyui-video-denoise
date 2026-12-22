"""Exercise the package that a user installs from a release."""

import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
from email.parser import HeaderParser
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def _why_uv_cannot_build_offline(project: Path) -> str | None:
    """Return why the uv on PATH cannot build ``project`` offline, or None if its version is not the reason.

    Offline, uv builds with the uv_build bundled in it, which has uv's own version, and only when that version
    satisfies the project's build requirement; otherwise it has to download uv_build.

    """
    uv = subprocess.run(["uv", "--version"], capture_output=True, text=True, check=True).stdout.split()[1]
    with (project / "pyproject.toml").open("rb") as stream:
        requires = tomllib.load(stream)["build-system"]["requires"]
    for text in requires:
        backend = Requirement(text)
        if canonicalize_name(backend.name) == "uv-build" and not backend.specifier.contains(uv, prereleases=True):
            return f"uv {uv} cannot build offline: the uv_build bundled in it does not satisfy {text}"
    return None


def _licence_fields(core_metadata: str) -> tuple[str | None, set[str]]:
    """Return the ``License-Expression`` and the ``License-File`` names of a release's core metadata."""
    headers = HeaderParser().parsestr(core_metadata)
    return headers["License-Expression"], set(headers.get_all("License-File", []))


def test_install_release_from_sdist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Build a wheel through the source distribution, install it with pip, and run its console script.

    The package folder is checked for files that must not ship first, and the project for its licence files, also
    where there is no uv to build with. The build runs offline, on the Python that runs the tests. A uv whose bundled
    uv_build does not satisfy the build requirement would have to download one, so the test skips then, except on CI
    (the ``CI`` variable set), where the release must build.

    Both archives must carry the licence: the licence files (``LICENSE`` and ``THIRD_PARTY_NOTICES.txt``, both
    required by name, and every other licence or notice file at the project's root) in the source distribution and in
    the wheel's ``licenses`` folder, named by ``License-File`` in the metadata of both, with the ``License-Expression``
    that ``pyproject.toml`` gives. uv_build ships only the files that ``license-files`` names, and neither twine nor
    PyPI refuses a release that ships none.

    """
    project = Path(__file__).resolve().parents[1]
    with (project / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream)["project"]
    version = metadata["version"]
    licenses = {path.name for pattern in ("LICEN[CS]E*", "COPYING*", "*NOTICE*") for path in project.glob(pattern)}
    required = {"LICENSE", "THIRD_PARTY_NOTICES.txt"}  # the licence, and InsightFace's notice for identity.py
    assert required <= licenses, f"{project} lacks {sorted(required - licenses)}: the release would ship without them"

    # uv_build ships every file of the package folder except bytecode caches, git-ignored ones included: modules, the
    # typing marker, any subpackage or data file, and also a stray hidden file or editor backup, which must go first.
    package_dir = project / "src" / "comfyui_video_denoise"
    package = [path.relative_to(package_dir) for path in package_dir.rglob("*") if path.is_file()]
    package = [p for p in package if "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}]
    stray = [p.as_posix() for p in package if any(part.startswith(".") or part.endswith("~") for part in p.parts)]
    assert not stray, f"these files in {package_dir} would ship in the release: {', '.join(sorted(stray))}"
    payload = {f"comfyui_video_denoise/{p.as_posix()}" for p in package}

    if shutil.which("uv") is None:
        pytest.skip("building release artifacts needs uv")
    dist = tmp_path / "dist"
    build = ["uv", "build", "--no-sources", "--offline", "--python", sys.executable, "--out-dir", dist, project]
    built = subprocess.run(build, check=False)
    if built.returncode:
        reason = _why_uv_cannot_build_offline(project)
        if reason is not None and not os.environ.get("CI"):
            pytest.skip(reason)
        pytest.fail(f"uv build exited with status {built.returncode}" + (f"; {reason}" if reason else ""))
    [sdist] = dist.glob("*.tar.gz")
    [wheel] = dist.glob("*.whl")

    # Check both archives before installing: the package files and the release metadata, nothing else.
    release = f"comfyui_video_denoise-{version}"
    with tarfile.open(sdist) as archive:
        source_files = {m.name.removeprefix(f"{release}/") for m in archive.getmembers() if not m.isdir()}
        source_info = archive.extractfile(f"{release}/PKG-INFO")
        assert source_info is not None
        with source_info:
            source_fields = _licence_fields(source_info.read().decode())
    source_metadata = {"PKG-INFO", "README.md", "pyproject.toml", "pyproject.toml.orig"} | licenses
    assert source_files - source_metadata == {f"src/{name}" for name in payload}
    assert licenses <= source_files, f"the source distribution lacks {sorted(licenses - source_files)}"
    with ZipFile(wheel) as archive:
        wheel_files = {item.filename for item in archive.infolist() if not item.is_dir()}
        wheel_fields = _licence_fields(archive.read(f"{release}.dist-info/METADATA").decode())
    wheel_metadata = {f"{release}.dist-info/{name}" for name in ("WHEEL", "METADATA", "RECORD", "entry_points.txt")}
    license_metadata = {f"{release}.dist-info/licenses/{name}" for name in licenses}
    assert wheel_files - license_metadata == payload | wheel_metadata
    assert license_metadata <= wheel_files, f"the wheel lacks {sorted(license_metadata - wheel_files)}"
    for name, (expression, license_files) in (("PKG-INFO", source_fields), ("METADATA", wheel_fields)):
        assert expression is not None, f"{name} has no License-Expression"
        assert expression == metadata.get("license"), f"{name}'s License-Expression is {expression!r}"
        assert license_files == licenses, f"{name} names the licence files {sorted(license_files)}"

    # Use a fresh interpreter and run outside the checkout so an editable install cannot supply missing files.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = tmp_path / "user-env"
    subprocess.run([sys.executable, "-Im", "venv", env], check=True)
    scripts = env / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    pip = [python, "-Im", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run([*pip, "install", "--no-index", "--no-deps", wheel], check=True)
    command = scripts / ("comfyui-video-denoise.exe" if os.name == "nt" else "comfyui-video-denoise")
    result = subprocess.run([command, "--version"], text=True, capture_output=True, check=True)
    assert result.stdout.strip() == f"comfyui-video-denoise {version}"


def test_no_uv_source_reaches_a_project_that_adds_the_package() -> None:
    """Check that ``pyproject.toml`` names no uv source, such as a PyTorch index, for anything the package needs.

    uv applies a source to every project that adds the package from git or from a path. An index that stops at an old
    torch then leaves a project that needs a newer one without a solution.

    """
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as stream:
        data = tomllib.load(stream)
    extras = data["project"]["optional-dependencies"].values()
    needed = {canonicalize_name(Requirement(r).name) for rs in (data["project"]["dependencies"], *extras) for r in rs}
    assert {"torch", "torchvision", "numpy"} <= needed
    sources = data["tool"]["uv"].get("sources", {})
    assert {name for name in sources if canonicalize_name(name) in needed} == set()
