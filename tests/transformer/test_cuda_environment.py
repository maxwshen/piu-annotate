import pytest


@pytest.mark.cuda
def test_a100_executes_bfloat16_matmul():
    import torch

    assert torch.__version__.startswith("2.5.1")
    assert torch.cuda.is_available()
    assert "A100" in torch.cuda.get_device_name(0)
    x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
    y = x @ x
    assert y.dtype == torch.bfloat16
    assert torch.all(y == 64)
