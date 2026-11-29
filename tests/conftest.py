"""One model for the whole test session: GPU test modules share it (loading one per module runs out of memory)."""
import pytest
import torch


@pytest.fixture(scope="session")
def rt():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from llm_common.runtime import Runtime
    return Runtime(attn="sdpa").load()
