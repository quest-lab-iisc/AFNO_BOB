"""Regression checks for neuraloperator 2.0 checkpoint metadata."""

import pytest
import torch

from training.trainer import restore_operator_weights


def test_restore_keeps_config_separate_from_parameters():
    model = torch.nn.Linear(2, 1)
    state = model.state_dict()
    state["_metadata"] = {"n_modes": (8, 8)}
    target = torch.nn.Linear(2, 1)
    restore_operator_weights(target, state)
    assert "_metadata" in state
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)


@pytest.mark.parametrize("key", ["weight", "extra", "_metadata"])
def test_restore_rejects_missing_or_unexpected_parameters(key):
    model = torch.nn.Linear(2, 1)
    state = model.state_dict()
    if key == "weight":
        del state[key]
    else:
        state[key] = torch.zeros(1)
    with pytest.raises(RuntimeError):
        restore_operator_weights(model, state)
