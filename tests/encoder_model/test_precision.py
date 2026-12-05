import contextlib

import pytest
import torch
from torch import nn

from src.encoder_model.precision import (
    precision_of,
    autocast_for,
    device_type_of,
    inference_context,
)


def test_device_type_is_the_first_parameters_device() -> None:
    assert device_type_of(nn.Linear(2, 2)) == "cpu"


def test_a_model_without_parameters_reports_cpu() -> None:
    assert device_type_of(nn.ReLU()) == "cpu"


def test_fp32_is_a_no_op_context() -> None:
    assert isinstance(autocast_for(nn.Linear(2, 2), "fp32"), contextlib.nullcontext)


@pytest.mark.parametrize(
    ("precision", "dtype"), [("bf16", torch.bfloat16), ("fp16", torch.float16)]
)
def test_lower_precisions_autocast_on_the_models_device(
    precision: str, dtype: torch.dtype
) -> None:
    with autocast_for(nn.Linear(2, 2), precision):  # type: ignore[arg-type]
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == dtype
    assert not torch.is_autocast_enabled("cpu")


def test_weights_stay_float32_while_ops_run_in_bf16() -> None:
    model = nn.Linear(4, 4)
    with autocast_for(model, "bf16"):
        output = model(torch.randn(2, 4))
    assert output.dtype == torch.bfloat16
    assert model.weight.dtype == torch.float32


class TestInferenceContext:
    def test_runs_in_eval_mode_without_a_graph_then_restores_train_mode(
        self,
    ) -> None:
        layer = nn.Linear(2, 2).train(True)
        with inference_context(layer, "fp32"):
            assert layer.training is False
            assert torch.is_grad_enabled() is False
            output = layer(torch.randn(1, 2))
        assert not output.requires_grad
        assert layer.training is True

    def test_keeps_eval_mode_for_a_model_already_in_eval(self) -> None:
        layer = nn.Linear(2, 2).eval()
        with inference_context(layer, "fp32"):
            pass
        assert layer.training is False

    def test_restores_the_mode_when_the_body_raises(self) -> None:
        layer = nn.Linear(2, 2).train(True)
        with pytest.raises(RuntimeError):
            with inference_context(layer, "fp32"):
                raise RuntimeError("forward failed")
        assert layer.training is True
        assert torch.is_grad_enabled() is True

    def test_applies_autocast_at_the_requested_precision(self) -> None:
        layer = nn.Linear(4, 4)
        with inference_context(layer, "bf16"):
            assert layer(torch.randn(2, 4)).dtype == torch.bfloat16

    def test_an_eval_transformer_layer_runs_at_bf16_on_cpu(self) -> None:
        # torch 2.4's fused eval-mode kernel ignored CPU autocast and raised
        # "mat1 and mat2 must have the same dtype" here; fixed in later torch
        layer = nn.TransformerEncoderLayer(8, nhead=2, batch_first=True)
        with inference_context(layer, "bf16"):
            output = layer(torch.randn(2, 3, 8))
        assert output.shape == (2, 3, 8)


def test_precision_of_reads_each_precision() -> None:
    assert [precision_of(text) for text in ("fp32", "fp16", "bf16")] == [
        "fp32",
        "fp16",
        "bf16",
    ]


def test_precision_of_refuses_anything_else() -> None:
    with pytest.raises(ValueError, match="'fp8' is not a precision"):
        precision_of("fp8")
