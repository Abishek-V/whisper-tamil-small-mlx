"""Tests run MLX on the CPU, so they never compete with a benchmark on the GPU."""

import mlx.core as mx
import pytest

mx.set_default_device(mx.cpu)


@pytest.fixture(autouse=True)
def _no_local_data():
    """Each test starts with the real dataset location (tests that need data set it)."""
    from indic_whisper_mlx import data

    data.LOCAL_ROOT = None
    yield
    data.LOCAL_ROOT = None
