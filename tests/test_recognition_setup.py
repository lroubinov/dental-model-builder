from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from dental_model_builder import recognition_setup as setup
from dental_model_builder import gpu_detect


def test_existing_runtime_is_reused(tmp_path):
    runtime = tmp_path / "DentalModelSeg"
    (runtime / "Scripts").mkdir(parents=True)
    (runtime / "Scripts/python.exe").touch()
    (runtime / "dentalmodelseg-official.pt").touch()
    setup.ensure_runtime(tmp_path, lambda *_: pytest.fail("Unexpected installation"))


@pytest.mark.skipif(setup.os.name != "nt", reason="Windows runtime installer")
@pytest.mark.parametrize(("capability", "folder"), [((12, 0), "cuda128"), ((12, 1), "cuda128"),
                                                   ((8, 9), ""), ((6, 1), ""), (None, "")])
def test_runtime_root_selects_the_cuda_build(tmp_path, monkeypatch, capability, folder):
    monkeypatch.setenv("DENTALMODELSEG_HOME", str(tmp_path))
    monkeypatch.setattr(gpu_detect, "driver_cuda_capability", lambda: capability)
    setup.cuda128_required.cache_clear()
    try:
        assert setup.runtime_root() == tmp_path / folder
    finally:
        setup.cuda128_required.cache_clear()


@pytest.mark.skipif(setup.os.name != "nt", reason="Windows runtime installer")
def test_rtx50_install_uses_matching_packages_and_reuses_weights(tmp_path, monkeypatch):
    contents = b"verified weights"
    previous = tmp_path / "DentalModelSeg" / "dentalmodelseg-official.pt"
    previous.parent.mkdir()
    previous.write_bytes(contents)
    monkeypatch.setattr(setup, "sys", SimpleNamespace(executable="python", version_info=(3, 13), maxsize=2**63-1))
    monkeypatch.setattr(setup, "WEIGHTS_SHA256", sha256(contents).hexdigest())
    monkeypatch.setattr(setup, "urlopen", lambda *_args, **_kwargs: pytest.fail("Weights should be reused"))
    calls = []

    def install(command, **options):
        calls.append(command)
        if "venv" in command:
            scripts = Path(command[-1]) / "Scripts"
            scripts.mkdir(parents=True)
            (scripts / "python.exe").touch()

    monkeypatch.setattr(setup.subprocess, "run", install)
    root = tmp_path / "cuda128"
    setup.ensure_runtime(root, lambda *_: None)
    assert "torch==2.11.0+cu128" in calls[1]
    assert "torchvision==0.26.0+cu128" in calls[1]
    assert setup.WHEEL_CUDA128 in calls[2]
    assert (root / "DentalModelSeg" / previous.name).read_bytes() == contents
    assert previous.read_bytes() == contents


@pytest.mark.skipif(setup.os.name != "nt", reason="Windows runtime installer")
def test_failed_download_can_retry_without_publishing_partial_weights(tmp_path, monkeypatch):
    contents = b"verified weights"
    monkeypatch.setattr(setup, "sys", SimpleNamespace(executable="python", version_info=(3, 13), maxsize=2**63-1))
    def install(command, **options):
        if "venv" in command:
            scripts = Path(command[-1]) / "Scripts"
            scripts.mkdir(parents=True, exist_ok=True)
            (scripts / "python.exe").touch()
    monkeypatch.setattr(setup.subprocess, "run", install)
    downloads = iter([b"damaged", contents])
    monkeypatch.setattr(setup, "urlopen", lambda *_args, **_kwargs: BytesIO(next(downloads)))
    monkeypatch.setattr(setup, "WEIGHTS_SHA256", sha256(contents).hexdigest())
    with pytest.raises(setup.ModelBuildError, match="checksum"):
        setup.ensure_runtime(tmp_path, lambda *_: None)
    model = tmp_path / "DentalModelSeg/dentalmodelseg-official.pt"
    assert not model.exists()
    setup.ensure_runtime(tmp_path, lambda *_: None)
    assert model.read_bytes() == contents
