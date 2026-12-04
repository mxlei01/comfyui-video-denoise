"""Test the installer that makes ComfyUI load the package's nodes."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from comfyui_video_denoise import nodes
from comfyui_video_denoise.install import LOADER, MARKER, install_node


def test_install_node_writes_the_loader(tmp_path: Path) -> None:
    """Check that the loader is written, and rewritten on a second run."""
    (tmp_path / "main.py").write_text("")
    msgs = install_node(tmp_path, check_import=False)
    init = tmp_path / "custom_nodes" / "comfyui-video-denoise" / "__init__.py"
    assert init.read_text() == LOADER
    assert MARKER in LOADER
    assert any("wrote" in m for m in msgs)
    install_node(tmp_path, check_import=False)  # running it again just rewrites the loader


def test_install_node_replaces_an_old_loader_with_one_comfyui_can_import(tmp_path: Path) -> None:
    """Check that a loader from an older installer is replaced by one that imports the way ComfyUI imports nodes."""
    (tmp_path / "main.py").write_text("")
    init = tmp_path / "custom_nodes" / "comfyui-video-denoise" / "__init__.py"
    init.parent.mkdir(parents=True)
    init.write_text(
        f'"""Old loader ({MARKER})."""\n\nfrom comfyui_video_denoise.old_nodes import NODE_CLASS_MAPPINGS\n'
    )
    install_node(tmp_path, check_import=False)
    assert init.read_text() == LOADER
    # ComfyUI's load_custom_node imports a node folder from its __init__.py like this
    spec = importlib.util.spec_from_file_location("comfyui-video-denoise", init)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.NODE_CLASS_MAPPINGS is nodes.NODE_CLASS_MAPPINGS
    assert module.NODE_DISPLAY_NAME_MAPPINGS is nodes.NODE_DISPLAY_NAME_MAPPINGS


def test_install_node_refuses_foreign_folders_and_non_comfyui(tmp_path: Path) -> None:
    """Check that a folder without main.py, and a node folder someone else wrote, are refused."""
    with pytest.raises(FileNotFoundError):
        install_node(tmp_path, check_import=False)
    (tmp_path / "main.py").write_text("")
    (tmp_path / "custom_nodes" / "comfyui-video-denoise").mkdir(parents=True)
    (tmp_path / "custom_nodes" / "comfyui-video-denoise" / "__init__.py").write_text("# someone else's node\n")
    with pytest.raises(FileExistsError):
        install_node(tmp_path, check_import=False)


@pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", "", ".", "..", Path("a/b")])
def test_install_node_refuses_a_name_that_is_not_one_folder_name(name: str | Path, tmp_path: Path) -> None:
    """Check that a name that would put the loader outside custom_nodes, below it or in it, is refused unwritten.

    Without the check, ``../escape`` would write the loader next to custom_nodes, ``a/b`` in a folder below a node
    folder, where ComfyUI does not look, and an empty name or ``.`` into custom_nodes itself. A path is refused as its
    text.

    """
    (tmp_path / "main.py").write_text("")
    refused = f"{str(name)!r} is not a folder name: give one name, without / or \\, for the folder in custom_nodes"
    with pytest.raises(ValueError, match=re.escape(refused)):
        install_node(tmp_path, name=name, check_import=False)
    assert list(tmp_path.rglob("*")) == [tmp_path / "main.py"]


def test_install_node_takes_a_path_as_the_name(tmp_path: Path) -> None:
    """Check that a name given as a one-part path, as ``Path("nodes")``, names the node folder as its text does."""
    (tmp_path / "main.py").write_text("")
    install_node(tmp_path, name=Path("nodes"), check_import=False)
    assert (tmp_path / "custom_nodes" / "nodes" / "__init__.py").read_text() == LOADER


def _fake_venv_python(root: Path, script: str) -> None:
    """Give the checkout ``root`` a ``.venv/bin/python`` that runs ``script`` (a shell script body)."""
    py = root / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(f"#!/bin/sh\n{script}\n")
    py.chmod(0o755)


def test_install_node_checks_the_import_with_the_checkouts_python(tmp_path: Path) -> None:
    """Check the import test with the checkout's .venv Python, once importable and once not, with its advice then."""
    (tmp_path / "main.py").write_text("")
    _fake_venv_python(tmp_path, f'exec "{sys.executable}" "$@"')  # this environment, which has the package
    assert any("imports comfyui_video_denoise from" in m for m in install_node(tmp_path))
    _fake_venv_python(tmp_path, "exit 1")
    advice = (
        "ComfyUI's Python cannot import comfyui_video_denoise yet. In the checkout run "
        "`uv add comfyui-video-denoise` (uv-managed) "
        f"or `{tmp_path / '.venv' / 'bin' / 'python'} -m pip install comfyui-video-denoise`, or either with the "
        "path of a clone in place of the name, then restart ComfyUI."
    )
    assert advice in install_node(tmp_path)
