"""Test the default locations and the environment variables that set them."""

from pathlib import Path

import pytest
from conftest import found

from comfyui_video_denoise import __version__, config
from comfyui_video_denoise.cli import build_parser, main


def test_default_checkout_uses_the_current_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the default checkout, node installer and data folders under the current user's home."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for var in ("COMFYUI_ROOT", "COMFYUI_VIDEO_DENOISE_MODELS", "COMFYUI_VIDEO_DENOISE_CACHE"):
        monkeypatch.delenv(var, raising=False)
    root = tmp_path / "ComfyUI"
    assert config.comfyui_root() == root
    assert config.models_dir() == root / "models"
    assert config.cache_dir() == root / "output" / "video_denoise_cache"
    assert build_parser().parse_args(["install-node"]).comfyui == str(root)


def test_a_leading_tilde_in_each_path_setting_is_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that ``~`` at the start of the checkout, model and cache variables is expanded.

    The variables are COMFYUI_ROOT, COMFYUI_VIDEO_DENOISE_MODELS and COMFYUI_VIDEO_DENOISE_CACHE.

    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("COMFYUI_ROOT", "~/comfy")
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", "~/models")
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_CACHE", "~/cache")
    assert config.comfyui_root() == tmp_path / "comfy"
    assert config.models_dir() == tmp_path / "models"
    assert config.raft_dir() == tmp_path / "models" / "optical_flow"
    assert config.cache_dir() == tmp_path / "cache"


def test_a_setting_that_is_set_but_empty_counts_as_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that an empty variable, as a compose file or a service unit may set it, gives the default, not ``.``."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for var in ("COMFYUI_ROOT", "COMFYUI_VIDEO_DENOISE_MODELS", "COMFYUI_VIDEO_DENOISE_CACHE", "COMFY_URL"):
        monkeypatch.setenv(var, "")
    root = tmp_path / "ComfyUI"
    assert config.comfyui_root() == root
    assert config.models_dir() == root / "models"
    assert config.cache_dir() == root / "output" / "video_denoise_cache"
    assert config.comfy_url() == "http://127.0.0.1:8188"
    assert build_parser().parse_args(["install-node"]).comfyui == str(root)


def test_cache_and_comfyui_expand_a_leading_tilde(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a ``~`` the shell left as it is, after ``=``, is the home directory; other folders stay as written."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    parser = build_parser()
    assert parser.parse_args(["evaluate", "a.mov", "--cache=~/cache"]).cache == str(tmp_path / "cache")
    assert parser.parse_args(["install-node", "--comfyui=~/comfy"]).comfyui == str(tmp_path / "comfy")
    assert parser.parse_args(["evaluate", "a.mov", "--cache=./x/~/y/"]).cache == "./x/~/y/"
    assert parser.parse_args(["install-node", "--comfyui", "comfy/"]).comfyui == "comfy/"


@pytest.mark.usefixtures("no_home")
def test_a_tilde_in_cache_or_comfyui_that_cannot_be_expanded_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that ``--cache=~/...`` or ``--comfyui=~/...`` with no home directory stops the command, not the folder."""
    for argv in (["evaluate", "a.mov", "b.mov", "--cache=~/cache"], ["install-node", "--comfyui=~/comfy"]):
        with pytest.raises(SystemExit) as stopped:
            main(argv)
        assert stopped.value.code == 2  # argparse's usage error
        option, value = argv[-1].split("=")
        reason = "(no home directory, or an unknown user): give a full path"
        assert f"error: argument {option}: cannot expand the ~ in {value} {reason}\n" in capsys.readouterr().err


@pytest.mark.usefixtures("no_home")
def test_a_tilde_that_cannot_be_expanded_raises_and_names_the_variable_to_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a ``~`` with no home directory to stand for is refused, not kept as a relative path.

    With nothing set, every path comes from the default checkout, ``~/ComfyUI``, so the error names COMFYUI_ROOT.
    A ``~`` in a variable, or a ``~name`` of a user nobody knows, names that variable.

    """
    for path in (config.comfyui_root, config.models_dir, config.raft_dir, config.insightface_dir, config.cache_dir):
        with pytest.raises(RuntimeError, match="set COMFYUI_ROOT to a full path"):
            path()
    for var, path in (
        ("COMFYUI_ROOT", config.comfyui_root),
        ("COMFYUI_VIDEO_DENOISE_MODELS", config.raft_dir),
        ("COMFYUI_VIDEO_DENOISE_CACHE", config.cache_dir),
    ):
        monkeypatch.setenv(var, "~/elsewhere")
        with pytest.raises(RuntimeError, match=f"set {var} to a full path"):
            path()
    monkeypatch.setenv("HOME", str(tmp_path))  # a home directory, but another user's that cannot be found
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_CACHE", "~nobody-known/cache")
    with pytest.raises(RuntimeError, match="set COMFYUI_VIDEO_DENOISE_CACHE to a full path"):
        config.cache_dir()


@pytest.mark.usefixtures("no_home")
def test_a_path_set_in_full_needs_no_home_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the model folder and the cache, each set as a full path, work with no home and no COMFYUI_ROOT."""
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    assert config.models_dir() == tmp_path / "models"
    assert config.raft_dir() == tmp_path / "models" / "optical_flow"
    assert config.insightface_dir() == tmp_path / "models" / "insightface" / "buffalo_l"
    with pytest.raises(RuntimeError, match="set COMFYUI_ROOT"):
        config.cache_dir()  # its default is still under the checkout
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_CACHE", str(tmp_path / "cache"))
    assert config.cache_dir() == tmp_path / "cache"


@pytest.mark.usefixtures("no_home")
def test_the_command_line_starts_without_a_home_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that every command starts with no home directory, and that install-node then asks for its checkout."""
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert (stopped.value.code, capsys.readouterr().out) == (0, f"comfyui-video-denoise {__version__}\n")
    for command in ("stabilize", "evaluate", "identity", "review", "install-node"):
        with pytest.raises(SystemExit) as stopped:
            main([command, "--help"])
        assert stopped.value.code == 0
    capsys.readouterr()
    with pytest.raises(SystemExit) as stopped:
        main(["install-node"])  # no --comfyui, and no default
    assert stopped.value.code == 2  # argparse's usage error, not a traceback
    assert "pass --comfyui or set COMFYUI_ROOT to a full path" in capsys.readouterr().err
    (tmp_path / "main.py").write_text("")  # a ComfyUI checkout
    main(["install-node", "--comfyui", str(tmp_path)])
    assert (tmp_path / "custom_nodes" / "comfyui-video-denoise" / "__init__.py").exists()


@pytest.mark.usefixtures("no_home")
def test_skip_conditions_count_models_as_missing_without_a_home_directory() -> None:
    """Check that ``found``, which the skip conditions call at collection, says False instead of raising.

    Without a home directory the default model folder cannot be worked out; an error there would stop the collection.

    """
    assert not found(config.raft_dir)
    assert not found(lambda: config.insightface_dir() / "det_10g.onnx")


def test_caption_font_follows_its_variable_like_the_other_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the caption font: DejaVu Sans Bold by default or when the variable is empty, else the variable's path.

    The variable is read each time, and a leading ``~`` in it is the home directory.

    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    default = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    monkeypatch.delenv("COMFYUI_VIDEO_DENOISE_FONT", raising=False)
    assert config.caption_font() == default
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", "")
    assert config.caption_font() == default
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", str(tmp_path / "fonts" / "Bold Face.ttf"))
    assert config.caption_font() == tmp_path / "fonts" / "Bold Face.ttf"
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", "~/fonts/x.ttf")
    assert config.caption_font() == tmp_path / "fonts" / "x.ttf"


@pytest.mark.usefixtures("no_home")
def test_a_tilde_in_the_caption_font_that_cannot_be_expanded_names_its_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the font's ``~`` with no home directory, or ``~name`` of an unknown user, raises; full paths work."""
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", "~/fonts/x.ttf")
    reason = r"cannot expand the ~ in ~/fonts/x.ttf \(no home directory, or an unknown user\)"
    with pytest.raises(RuntimeError, match=f"^{reason}: set COMFYUI_VIDEO_DENOISE_FONT to a full path$"):
        config.caption_font()
    monkeypatch.setenv("HOME", str(tmp_path))  # a home directory, but another user's that cannot be found
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", "~nobody-known/x.ttf")
    with pytest.raises(RuntimeError, match="set COMFYUI_VIDEO_DENOISE_FONT to a full path"):
        config.caption_font()
    monkeypatch.delenv("HOME")
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", str(tmp_path / "x.ttf"))
    assert config.caption_font() == tmp_path / "x.ttf"
    monkeypatch.delenv("COMFYUI_VIDEO_DENOISE_FONT")
    assert config.caption_font() == Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")  # no ~ in it


def test_config_follows_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check every default location: derived from COMFYUI_ROOT, and each overridden by its own variable."""
    for var in ("COMFYUI_VIDEO_DENOISE_MODELS", "COMFYUI_VIDEO_DENOISE_CACHE", "COMFY_URL"):
        monkeypatch.delenv(var, raising=False)
    root = tmp_path / "comfy"
    monkeypatch.setenv("COMFYUI_ROOT", str(root))
    assert config.comfyui_root() == root
    assert config.models_dir() == root / "models"
    assert config.raft_dir() == root / "models" / "optical_flow"
    assert config.insightface_dir() == root / "models" / "insightface" / "buffalo_l"
    assert config.cache_dir() == root / "output" / "video_denoise_cache"
    assert config.comfy_url() == "http://127.0.0.1:8188"
    assert build_parser().parse_args(["install-node"]).comfyui == str(root)  # the command's default checkout
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("COMFY_URL", "http://comfy.example:8188")
    assert config.models_dir() == tmp_path / "models"
    assert config.raft_dir() == tmp_path / "models" / "optical_flow"
    assert config.insightface_dir() == tmp_path / "models" / "insightface" / "buffalo_l"
    assert config.cache_dir() == tmp_path / "cache"
    assert config.comfy_url() == "http://comfy.example:8188"
