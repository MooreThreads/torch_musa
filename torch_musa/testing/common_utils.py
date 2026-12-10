"""Implement common function for test"""

from typing import Callable, Any
import os
import sys
import tempfile
import inspect
import subprocess
import contextlib
import functools
import importlib
from statistics import mean
import cloudpickle
import pytest

import torch
import torch.multiprocessing as mp
from torch.testing._comparison import (
    BooleanPair,
    NonePair,
    not_close_error_metas,
    NumberPair,
    TensorLikePair,
)
from torch.utils._mode_utils import no_dispatch
import torch_musa
from torch_musa.core._utils import _get_musa_arch


@contextlib.contextmanager
def tf32_off():
    """Disable MUDNN and muBLAS TF32 and restore their states on exit."""
    matmul = torch.backends.musa.matmul
    old_allow_tf32_matmul = matmul.allow_tf32
    try:
        matmul.allow_tf32 = False
        with torch.backends.mudnn.flags(allow_tf32=False):
            yield
    finally:
        matmul.allow_tf32 = old_allow_tf32_matmul


def with_tf32_off(function):
    """Run a test with TF32 disabled for MUSA convolutions and matmul."""

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        with tf32_off():
            return function(*args, **kwargs)

    return wrapped


def get_musa_arch() -> int:
    return _get_musa_arch()


@functools.lru_cache()
def get_cycles_per_ms() -> float:
    """Measure and return approximate number of cycles per millisecond for torch_musa._sleep"""

    def measure() -> float:
        start = torch_musa.Event(enable_timing=True)
        end = torch_musa.Event(enable_timing=True)
        start.record()
        torch_musa._sleep(1000000)
        end.record()
        end.synchronize()
        cycles_per_ms = 1000000 / start.elapsed_time(end)
        return cycles_per_ms

    # Get 10 values and remove the 2 max and 2 min and return the avg.
    # This is to avoid system disturbance that skew the results, e.g.
    # the very first musa call likely does a bunch of init, which takes
    # much longer than subsequent calls.

    num = 10
    vals = []
    for _ in range(num):
        vals.append(measure())
    vals = sorted(vals)
    return mean(vals[2 : num - 2])


@contextlib.contextmanager
def disable_functorch():
    guard = torch._C._DisableFuncTorch()  # type: ignore[attr-defined]
    try:
        yield
    finally:
        del guard


@contextlib.contextmanager
def freeze_rng_state():
    """
    no_dispatch needed for test_composite_compliance
    Some OpInfos use freeze_rng_state for rng determinism, but
    test_composite_compliance overrides dispatch for all torch functions
    which we need to disable to get and set rng state
    """
    with no_dispatch(), disable_functorch():
        rng_state = torch.get_rng_state()
        musa_rng_state = None
        if torch_musa.is_available():
            musa_rng_state = torch_musa.get_rng_state()
    try:
        yield
    finally:
        # Modes are not happy with torch.musa.set_rng_state
        # because it clones the state (which could produce a Tensor Subclass)
        # and then grabs the new tensor's data pointer in generator.set_state.
        #
        # In the long run torch.musa.set_rng_state should probably be
        # an operator.
        #
        # NB: Mode disable is to avoid running cross-ref tests on thes seeding
        with no_dispatch(), disable_functorch():
            if musa_rng_state is not None:
                torch_musa.set_rng_state(musa_rng_state)
            torch.set_rng_state(rng_state)


def cpu_and_musa():
    return ("cpu", pytest.param("musa", marks=pytest.mark.needs_musa))


def needs_musa(test_func):
    return pytest.mark.needs_musa(test_func)


class ImagePair(TensorLikePair):
    """image pair definition"""

    def __init__(
        self,
        actual,
        expected,
        *,
        mae=False,
        **other_parameters,
    ):
        if all(isinstance(input, PIL.Image.Image) for input in [actual, expected]):
            actual, expected = [to_image_tensor(input) for input in [actual, expected]]

        super().__init__(actual, expected, **other_parameters)
        self.mae = mae

    def compare(self) -> None:
        """ImagePair comparison main logic"""
        actual, expected = self.actual, self.expected

        self._compare_attributes(actual, expected)
        actual, expected = self._equalize_attributes(actual, expected)

        if self.mae:
            if actual.dtype is torch.uint8:
                actual, expected = actual.to(torch.int), expected.to(torch.int)
            mae = float(torch.abs(actual - expected).float().mean())
            if mae > self.atol:
                self._fail(
                    AssertionError,
                    f"The MAE of the images is {mae}, but only {self.atol} is allowed.",
                )
        else:
            super()._compare_values(actual, expected)


def assert_close(
    actual,
    expected,
    *,
    allow_subclasses=True,
    rtol=None,
    atol=None,
    equal_nan=False,
    check_device=True,
    check_dtype=True,
    check_layout=True,
    check_stride=False,
    msg=None,
    **kwargs,
):
    """
    Superset of :func:`torch.testing.assert_close` with support for PIL vs.
    tensor image comparison
    """

    error_metas = not_close_error_metas(
        actual,
        expected,
        pair_types=(
            NonePair,
            BooleanPair,
            NumberPair,
            ImagePair,
            TensorLikePair,
        ),
        allow_subclasses=allow_subclasses,
        rtol=rtol,
        atol=atol,
        equal_nan=equal_nan,
        check_device=check_device,
        check_dtype=check_dtype,
        check_layout=check_layout,
        check_stride=check_stride,
        **kwargs,
    )

    if error_metas:
        raise error_metas[0].to_error(msg)


assert_equal = functools.partial(assert_close, rtol=0, atol=0)


_SUBPROCESS_INVOKE_CMD = [sys.executable, "-m", "torch_musa.testing.common_utils"]


# pylint: disable=W1510,C0301,C0103
def spawn_isolated_test(fn: Callable[..., Any]) -> Callable[..., None]:
    """Decorator to spawn subprocess for each test function.

    Basically, the tests share the same process after we run pytest tests/,
    which makes it impossible for some special tests' running environment
    to be isolated from others except that we launch each test one by one like
    pytest tests/test_01.py pytest tests/test_02/py ...

    An alternative solution is to create a new process for each test case.

    Usage:
    @spawn_isolated_test
    @pytest.mark.parametrize("param", [param0, param1])
    def test_foo(param):
        ...
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> None:
        ori_start_method = mp.get_start_method()
        with contextlib.suppress(RuntimeError):
            mp.set_start_method("spawn")

        env = os.environ.copy()

        PYTHONPATH = env.get("PYTHONPATH", "")
        fn_path = os.path.dirname(inspect.getmodule(fn).__file__)
        env["PYTHONPATH"] = f"{fn_path}:${PYTHONPATH}"

        with tempfile.TemporaryDirectory() as tempdir:
            output_filepath = os.path.join(tempdir, "subprocess_output.tmp")

            # Module-level tests can be imported in the clean subprocess. This
            # avoids serializing runtime globals such as torch.ops namespaces.
            module_name = getattr(fn, "__module__", None)
            qualified_name = getattr(fn, "__qualname__", None)
            if module_name and qualified_name and "<locals>" not in qualified_name:
                payload = (
                    module_name,
                    qualified_name,
                    args,
                    kwargs,
                    output_filepath,
                )
            else:
                # Keep cloudpickle for local functions and closures.
                payload = (fn, args, kwargs, output_filepath)
            input_bytes = cloudpickle.dumps(payload)

            # set cwd to /tmp to find module under python site-packages,
            # rather than torch_musa project directory.
            returned = subprocess.run(
                _SUBPROCESS_INVOKE_CMD,
                input=input_bytes,
                capture_output=True,
                env=env,
                cwd="/tmp",
            )
            try:
                with contextlib.suppress(RuntimeError):
                    mp.set_start_method(ori_start_method)
                returned.check_returncode()
                # print(returned.stdout)
            except Exception as e:
                raise RuntimeError(
                    f"[Error raised in subprocess]:\n" f"{returned.stderr.decode()}"
                ) from e

    return wrapper


def _run_subprocess():
    payload = cloudpickle.loads(sys.stdin.buffer.read())
    if isinstance(payload[0], str):
        module_name, qualified_name, args, kwargs, _ = payload
        func = importlib.import_module(module_name)
        for name in qualified_name.split("."):
            func = getattr(func, name)
        while hasattr(func, "__wrapped__"):
            func = func.__wrapped__
    else:
        func, args, kwargs, _ = payload
    func(*args, **kwargs)


if __name__ == "__main__":
    _run_subprocess()
