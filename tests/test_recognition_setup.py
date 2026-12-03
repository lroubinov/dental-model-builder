from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from dental_model_builder import recognition_setup as setup


def test_existing_runtime_is_reused(tmp_path):
    runtime = tmp_path / "DentalModelSeg"
    (runtime / "Scripts").mkdir(parents=True)
    (runtime / "Scripts/python.exe").touch()
    (runtime / "dentalmodelseg-official.pt").touch()
    setup.ensure_runtime(tmp_path, lambda *_: pytest.fail("Unexpected installation"))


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
