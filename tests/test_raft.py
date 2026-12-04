"""Test loading RAFT-large on the CPU, with a stand-in for the download of its weights."""

import re
from pathlib import Path

import pytest
import torch
from torchvision.models.optical_flow import raft_large

from comfyui_video_denoise.raft import WEIGHTS, load_raft


def test_load_raft_downloads_once_into_the_optical_flow_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Check that missing weights are downloaded once into <models>/optical_flow and loaded into an eval model."""
    state = raft_large(weights=None).state_dict()  # random weights stand in for the real file
    downloads: list[dict[str, str | None]] = []

    def fake_download(url: str, dst: str, hash_prefix: str | None = None, progress: bool = True) -> None:
        """Record the download and write the stand-in weights where it would go."""
        downloads.append({"url": url, "dst": dst, "hash_prefix": hash_prefix})
        torch.save(state, dst)

    monkeypatch.setattr(torch.hub, "download_url_to_file", fake_download)
    monkeypatch.setenv("COMFYUI_ROOT", str(tmp_path / "ComfyUI"))  # nothing falls back to the machine's checkout
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    load_raft("cpu")
    model = load_raft("cpu")  # finds the file this time
    # the folder and the file name that ComfyUI's Load Optical Flow Model reads
    path = tmp_path / "models" / "optical_flow" / "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
    # the download checks that the file's SHA-256 starts with the digits its name ends in
    assert downloads == [{"url": WEIGHTS.url, "dst": str(path), "hash_prefix": "ff5fadd5"}]
    assert not any(module.training for module in model.modules())
    loaded = model.state_dict()
    assert all(torch.equal(loaded[k], v) for k, v in state.items())


def test_load_raft_keeps_no_download_whose_hash_does_not_match(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Check that a downloaded file whose SHA-256 is not the one its name gives is refused and not kept.

    torch's own download runs, from a local file that stands in for the server: weights of the right format, but
    not the published ones.

    """
    server = tmp_path / "server" / "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
    server.parent.mkdir()
    torch.save(raft_large(weights=None).state_dict(), server)
    download = torch.hub.download_url_to_file

    def from_local_file(url: str, dst: str, hash_prefix: str | None = None, progress: bool = True) -> None:
        """Download the stand-in file instead of ``url``, without a progress bar."""
        download(server.as_uri(), dst, hash_prefix=hash_prefix, progress=False)

    monkeypatch.setattr(torch.hub, "download_url_to_file", from_local_file)
    with pytest.raises(RuntimeError, match=re.escape('invalid hash value (expected "ff5fadd5"')):
        load_raft("cpu", tmp_path / "weights")
    assert list((tmp_path / "weights").iterdir()) == []  # neither the weights nor the partial download


@pytest.mark.usefixtures("no_home")
def test_load_raft_without_a_home_directory_makes_no_folder_named_tilde(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Check that with no home directory loading RAFT raises before it makes a folder or downloads anything.

    A model folder that kept its ``~`` would be a relative path: the weights would go into ``./~/...`` in the
    current folder.

    """
    downloads: list[str] = []

    def fake_download(url: str, dst: str, hash_prefix: str | None = None, progress: bool = True) -> None:
        """Record the download."""
        downloads.append(dst)

    monkeypatch.setattr(torch.hub, "download_url_to_file", fake_download)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="set COMFYUI_ROOT to a full path"):
        load_raft("cpu")  # the default model folder, ~/ComfyUI/models
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", "~/models")
    with pytest.raises(RuntimeError, match="set COMFYUI_VIDEO_DENOISE_MODELS to a full path"):
        load_raft("cpu")
    assert (downloads, list(tmp_path.iterdir())) == ([], [])
