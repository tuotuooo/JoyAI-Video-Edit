import os
from dataclasses import dataclass
from typing import Tuple, Union

import torch

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.utils import BaseOutput, logging
from diffusers.schedulers.scheduling_utils import SchedulerMixin


logger = logging.get_logger(__name__)


def sigma_override(sigmas: torch.Tensor) -> torch.Tensor:
    """Env-gated sigma schedule override (compat layer; no-op when unset).

    JOYOMNI_SIGMA_SHIFT=<float> re-applies sd3_time_shift with an arbitrary
    shift instead of the trained config.shift (5.159).  JOYOMNI_SIGMAS accepts
    an explicit descending list of num_inference_steps+1 sigmas, which wins over
    the shift form.  Both keep sigma[0]=1 and sigma[-1]=0 so the Euler schedule
    stays a valid flow-matching path, and only change where the intermediate
    SNR levels land (i.e. which denoise pass owns the high-frequency detail).
    """
    explicit = os.environ.get("JOYOMNI_SIGMAS", "").strip()
    shift_raw = os.environ.get("JOYOMNI_SIGMA_SHIFT", "").strip()
    if not explicit and not shift_raw:
        return sigmas
    dtype, device = sigmas.dtype, sigmas.device
    if explicit:
        vals = [float(v) for v in explicit.split(",") if v.strip()]
        if len(vals) != sigmas.numel():
            raise ValueError(
                f"JOYOMNI_SIGMAS needs {sigmas.numel()} values, got {len(vals)}"
            )
        out = torch.tensor(vals, dtype=dtype, device=device)
    else:
        shift = float(shift_raw)
        t = torch.linspace(1, 0, sigmas.numel(), dtype=dtype, device=device)
        out = (shift * t) / (1 + (shift - 1) * t)
    if abs(float(out[0]) - 1.0) > 1e-3 or abs(float(out[-1])) > 1e-3:
        raise ValueError("JOYOMNI_SIGMAS must start at 1 and end at 0")
    if not torch.all(out[:-1] >= out[1:] - 1e-6):
        raise ValueError("JOYOMNI_SIGMAS must be monotonically descending")
    return out


@dataclass
class FlowMatchDiscreteSchedulerOutput(BaseOutput):

    prev_sample: torch.FloatTensor


class FlowMatchDiscreteScheduler(SchedulerMixin, ConfigMixin):

    _compatibles = []
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        reverse: bool = True,
        solver: str = "euler",
    ):
        sigmas = torch.linspace(1, 0, num_train_timesteps + 1)

        if not reverse:
            sigmas = sigmas.flip(0)

        self.sigmas = sigmas
        self.timesteps = (
            sigmas[:-1] * num_train_timesteps).to(dtype=torch.float32)

        self._step_index = None

        self.supported_solver = ["euler"]
        if solver not in self.supported_solver:
            raise ValueError(
                f"Solver {solver} not supported. Supported solvers: {self.supported_solver}"
            )

    @property
    def step_index(self):
        return self._step_index

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Union[str, torch.device] = None,
    ):
        self.num_inference_steps = num_inference_steps

        sigmas = torch.linspace(1, 0, num_inference_steps + 1)
        sigmas = self.sd3_time_shift(sigmas)
        sigmas = sigma_override(sigmas)

        if not self.config.reverse:
            sigmas = 1 - sigmas

        self.sigmas = sigmas
        self.timesteps = (sigmas[:-1] * self.config.num_train_timesteps).to(
            dtype=torch.float32, device=device
        )

        self._step_index = None

    def index_for_timestep(self, timestep, schedule_timesteps=None):
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps

        return (schedule_timesteps == timestep).nonzero()[0].item()

    def _init_step_index(self, timestep):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.to(self.timesteps.device)
        self._step_index = self.index_for_timestep(timestep)

    def sd3_time_shift(self, t: torch.Tensor):
        return (self.config.shift * t) / (1 + (self.config.shift - 1) * t)

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        sample: torch.FloatTensor,
        return_dict: bool = True,
    ) -> Union[FlowMatchDiscreteSchedulerOutput, Tuple]:

        if (
            isinstance(timestep, int) or
            isinstance(timestep, torch.IntTensor) or
            isinstance(timestep, torch.LongTensor)
        ):
            raise ValueError(
                (
                    "Passing integer indices (e.g. from `enumerate(timesteps)`) as timesteps to"
                    " `EulerDiscreteScheduler.step()` is not supported. Make sure to pass"
                    " one of the `scheduler.timesteps` as a timestep."
                ),
            )

        if self.step_index is None:
            self._init_step_index(timestep)

        sample = sample.to(torch.float32)

        dt = self.sigmas[self.step_index + 1] - self.sigmas[self.step_index]

        if self.config.solver == "euler":
            prev_sample = sample + model_output.to(torch.float32) * dt
        else:
            raise ValueError(
                f"Solver {self.config.solver} not supported. Supported solvers: {self.supported_solver}"
            )

        self._step_index += 1

        if not return_dict:
            return (prev_sample,)

        return FlowMatchDiscreteSchedulerOutput(prev_sample=prev_sample)
