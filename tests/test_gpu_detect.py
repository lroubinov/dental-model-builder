import json
from types import SimpleNamespace

from dental_model_builder import gpu_detect


def _probe(**result):
    return "loading torch\n" + gpu_detect._MARKER + json.dumps(result) + "\n"


def test_a_working_card_is_used():
    status = gpu_detect.parse_probe(_probe(cuda=True, ok=True, name="NVIDIA GeForce GTX 1080", memory_gb=8.0,
                                           capability="6.1"))
    assert status.usable and status.state == "ready"
    assert status.summary() == "Graphics card in use: NVIDIA GeForce GTX 1080 (8 GB)"


def test_a_card_the_installed_build_cannot_run_falls_back_to_the_cpu():
    output = _probe(cuda=True, name="NVIDIA GeForce RTX 5070", memory_gb=12.0, capability="12.0",
                    error="RuntimeError: CUDA error: no kernel image is available for execution on the device")
    status = gpu_detect.parse_probe(output, ("NVIDIA GeForce RTX 5070", 12.0))
    assert not status.usable and status.state == "unsupported"
    assert "no kernel image" in status.detail
    assert "CPU" in status.summary()


def test_no_nvidia_card_means_cpu():
    status = gpu_detect.parse_probe(_probe(cuda=False))
    assert not status.usable and status.state == "none"


def test_a_crashed_check_is_not_treated_as_a_working_card():
    status = gpu_detect.parse_probe("Traceback\nImportError: DLL load failed", ("NVIDIA T400", 2.0))
    assert not status.usable and "DLL load failed" in status.detail


def test_before_installation_the_driver_decides(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_detect, "_driver_gpu", lambda: ("NVIDIA GeForce RTX 3060", 12.0))
    status = gpu_detect.detect_gpu(tmp_path)
    assert status.usable and status.state == "unverified"
    monkeypatch.setattr(gpu_detect, "_driver_gpu", lambda: None)
    assert gpu_detect.detect_gpu(tmp_path).state == "none"


def test_the_check_runs_in_the_recognition_runtime(tmp_path, monkeypatch):
    python = tmp_path / "DentalModelSeg" / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    calls = []

    def run(command, **options):
        calls.append((command, options["env"]))
        return SimpleNamespace(stdout=_probe(cuda=True, ok=True, name="Card", memory_gb=4.0), stderr="")

    monkeypatch.setattr(gpu_detect, "_driver_gpu", lambda: None)
    monkeypatch.setattr(gpu_detect.subprocess, "run", run)
    assert gpu_detect.detect_gpu(tmp_path).usable
    assert calls[0][0][0] == str(python)
    assert "PYTHONPATH" not in calls[0][1]


def test_saved_status_round_trips():
    status = gpu_detect.GpuStatus(False, "unsupported", "Card", 2.0, "3.5", "too old")
    assert gpu_detect.GpuStatus.from_json(status.to_json()) == status
    assert gpu_detect.GpuStatus.from_json("not json") is None


def test_a_gpu_failure_switches_recognition_to_the_cpu(monkeypatch):
    from dental_model_builder import tooth_based

    calls, messages = [], []
    monkeypatch.setattr(tooth_based, "saved_prediction", lambda scan, use_gpu, progress, **_: calls.append(use_gpu) or "cpu")
    try:
        assert tooth_based._cpu_fallback("scan", lambda message, _: messages.append(message), "no kernel image") == "cpu"
        assert calls == [False]
        assert gpu_detect.gpu_failure() == "no kernel image"
        assert messages == ["GPU tooth recognition failed. Continuing on the CPU (slower)."]
    finally:
        gpu_detect.reset_gpu_failure()
