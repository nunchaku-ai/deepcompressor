# -*- coding: utf-8 -*-

import unittest

import torch
import torch.nn as nn

from deepcompressor.calib.config import SearchBasedCalibConfig, SearchBasedCalibObjective
from deepcompressor.calib.search import SearchBasedCalibrator
from deepcompressor.data.cache import TensorCache, TensorsCache
from deepcompressor.data.common import TensorType
from deepcompressor.utils.hooks import Hook


class _AddOutputHook(Hook):
    def __init__(self, delta: float) -> None:
        super().__init__(pre=False, post=True)
        self.delta = delta
        self.active_calls = 0

    def post_forward(self, module, input_args, input_kwargs, output):
        self.active_calls += 1
        return output + self.delta


class _HookedOutputCalibrator(SearchBasedCalibrator[SearchBasedCalibConfig, float]):
    def __init__(self, delta: float) -> None:
        super().__init__(
            tensor_type=TensorType.Weights,
            config=SearchBasedCalibConfig(objective=SearchBasedCalibObjective.OutputsError),
            w_quantizer=None,
            x_quantizer=None,
            y_quantizer=None,
            develop_dtype=torch.float32,
        )
        self.delta = delta
        self.error = None
        self.hook = None

    @property
    def population_size(self) -> int:
        return 1

    def get_best(self) -> torch.Tensor:
        return self.error

    def _ask(self) -> float:
        return self.delta

    def _tell(self, error: list[torch.Tensor]) -> None:
        self.error = error[0].detach().cpu()

    def _process_w_in_xw(self, w: torch.Tensor) -> torch.Tensor:
        return w

    def _process_y_in_yx(self, y: torch.Tensor, channels_dim=None) -> torch.Tensor:
        return y

    def _process_x_in_xw(self, x: torch.Tensor, channels_dim=None) -> torch.Tensor:
        return x

    def _process_x_in_yx(self, x: torch.Tensor, channels_dim=None) -> torch.Tensor:
        return x

    def _process_xw_in_yx(self, w: torch.Tensor) -> torch.Tensor:
        return w

    def _process_yw_in_yx(self, w: torch.Tensor) -> torch.Tensor:
        return w

    def _process_wgts_centric_mod(self, wgts, mods, update_state_dict: bool = True, **kwargs) -> None:
        self.hook = _AddOutputHook(self.candidate).register(mods)
        self._hooks.append(self.hook)


class StreamingReferenceTest(unittest.TestCase):
    def test_streaming_reference_matches_cached_reference_and_preserves_hooks(self) -> None:
        torch.manual_seed(0)
        module = nn.Linear(2, 2, bias=False)
        module.weight.data.copy_(torch.eye(2))
        eval_inputs = TensorsCache(
            TensorCache(
                data=[torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]])],
                channels_dim=-1,
                num_cached=2,
                num_total=2,
                num_samples=2,
            )
        )
        orig_wgts = [(module.weight, module.weight.detach().clone())]

        cached = _HookedOutputCalibrator(delta=2.0)
        cached_error = cached.calibrate(
            x_wgts=[module.weight],
            x_mods=[module],
            eval_inputs=eval_inputs,
            eval_module=module,
            orig_x_wgts=orig_wgts,
        )

        streamed = _HookedOutputCalibrator(delta=2.0)
        streamed_error = streamed.calibrate(
            x_wgts=[module.weight],
            x_mods=[module],
            eval_inputs=eval_inputs,
            eval_module=module,
            orig_x_wgts=orig_wgts,
            stream_ref=True,
        )

        self.assertTrue(torch.equal(streamed_error, cached_error))
        self.assertEqual(streamed.hook.active_calls, len(eval_inputs.front().data))


if __name__ == "__main__":
    unittest.main()
