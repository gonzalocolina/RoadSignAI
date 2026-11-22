import multiprocessing

import pytest

from roadsignai import rocm


def _node(tmp_path, idx: int, target: int, local_mem: int = 0) -> None:
    node = tmp_path / str(idx)
    node.mkdir()
    (node / "properties").write_text(
        f"cpu_cores_count 0\ngfx_target_version {target}\nsimd_count 6\nlocal_mem_size {local_mem}\n"
    )


def test_parse_and_name():
    assert rocm.parse_gfx_target("simd_count 6\ngfx_target_version 100305\n") == 100305
    assert rocm.parse_gfx_target("cpu_cores_count 12\n") == 0
    assert rocm.gfx_name(100305) == "gfx1035"
    assert rocm.gfx_name(90010) == "gfx90a"


@pytest.mark.parametrize(
    ("target", "expected"),
    [(100305, True), (100301, True), (100300, False), (110000, False), (90010, False)],
)
def test_override_only_for_rdna2_variants(target, expected):
    assert rocm.needs_rdna2_override(target) is expected


@pytest.fixture
def clean_runtime(monkeypatch):
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    monkeypatch.delenv("HSA_ENABLE_SDMA", raising=False)
    calls = []
    monkeypatch.setattr(multiprocessing, "get_start_method", lambda allow_none=False: None)
    monkeypatch.setattr(multiprocessing, "set_start_method", lambda method: calls.append(method))
    monkeypatch.setattr(rocm.sys, "platform", "linux")
    return calls


def test_configure_680m(tmp_path, clean_runtime, monkeypatch):
    _node(tmp_path, 0, 0)
    _node(tmp_path, 1, 100305)
    changed = rocm.configure(tmp_path)
    assert rocm.os.environ["HSA_OVERRIDE_GFX_VERSION"] == "10.3.0"
    assert "gfx1035" in changed["HSA_OVERRIDE_GFX_VERSION"]
    assert rocm.os.environ["HSA_ENABLE_SDMA"] == "0"
    assert clean_runtime == ["forkserver"]


def test_sdma_left_on_for_discrete_gpu(tmp_path, clean_runtime):
    _node(tmp_path, 1, 100300, local_mem=17163091968)
    changed = rocm.configure(tmp_path)
    assert "HSA_ENABLE_SDMA" not in changed
    assert "HSA_ENABLE_SDMA" not in rocm.os.environ


def test_configure_keeps_user_sdma(tmp_path, clean_runtime, monkeypatch):
    monkeypatch.setenv("HSA_ENABLE_SDMA", "1")
    _node(tmp_path, 1, 100305)
    assert "HSA_ENABLE_SDMA" not in rocm.configure(tmp_path)
    assert rocm.os.environ["HSA_ENABLE_SDMA"] == "1"


def test_configure_keeps_user_override(tmp_path, clean_runtime, monkeypatch):
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.1")
    _node(tmp_path, 1, 100305)
    changed = rocm.configure(tmp_path)
    assert rocm.os.environ["HSA_OVERRIDE_GFX_VERSION"] == "10.3.1"
    assert "HSA_OVERRIDE_GFX_VERSION" not in changed


def test_configure_noop_without_amd_gpu(tmp_path, clean_runtime):
    _node(tmp_path, 0, 0)
    assert rocm.configure(tmp_path) == {}
    assert rocm.configure(tmp_path / "missing") == {}
    assert clean_runtime == []
