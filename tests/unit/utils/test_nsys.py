# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import ast
import json
import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from nemo_rl.distributed.worker_group_utils import get_nsight_config_if_pattern_matches
from nemo_rl.utils import nsys
from nemo_rl.utils.nsys import (
    NsysConfig,
    apply_nsys_extra_options,
    build_inner_nsight_config,
    configure_nsys,
    maybe_gpu_profile_step,
    set_worker_gpu_metrics_device,
    worker_gpu_metrics_flag,
)


class MockPolicy:
    """Mock implementation of ProfilablePolicy for testing."""

    def __init__(self):
        self.start_gpu_profiling = Mock()
        self.stop_gpu_profiling = Mock()

    def __repr__(self):
        return "MockPolicy"


class TestMaybeGpuProfileStep:
    """Test cases for the maybe_gpu_profile_step function."""

    def test_no_environment_variables_set(self):
        """Test that function returns early when no environment variables are set."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", ""),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", ""),
        ):
            maybe_gpu_profile_step(policy, 5)

        # Should not call any profiling methods
        policy.start_gpu_profiling.assert_not_called()
        policy.stop_gpu_profiling.assert_not_called()

    def test_only_worker_patterns_set_raises_assertion_error(self):
        """Test that setting only NRL_NSYS_WORKER_PATTERNS raises AssertionError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", ""),
        ):
            with pytest.raises(
                AssertionError,
                match="Either both NRL_NSYS_WORKER_PATTERNS and NRL_NSYS_PROFILE_STEP_RANGE must be set",
            ):
                maybe_gpu_profile_step(policy, 5)

    def test_only_step_range_set_raises_assertion_error(self):
        """Test that setting only NRL_NSYS_PROFILE_STEP_RANGE raises AssertionError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", ""),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1:10"),
        ):
            with pytest.raises(
                AssertionError,
                match="Either both NRL_NSYS_WORKER_PATTERNS and NRL_NSYS_PROFILE_STEP_RANGE must be set",
            ):
                maybe_gpu_profile_step(policy, 5)

    def test_invalid_step_range_format_missing_colon(self):
        """Test that invalid step range format raises ValueError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1-10"),
        ):
            with pytest.raises(ValueError, match="not enough values to unpack"):
                maybe_gpu_profile_step(policy, 5)

    def test_invalid_step_range_format_non_integer_start(self):
        """Test that non-integer start value raises ValueError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "abc:10"),
        ):
            with pytest.raises(
                ValueError, match="Error parsing NRL_NSYS_PROFILE_STEP_RANGE"
            ):
                maybe_gpu_profile_step(policy, 5)

    def test_invalid_step_range_format_non_integer_stop(self):
        """Test that non-integer stop value raises ValueError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1:xyz"),
        ):
            with pytest.raises(
                ValueError, match="Error parsing NRL_NSYS_PROFILE_STEP_RANGE"
            ):
                maybe_gpu_profile_step(policy, 5)

    def test_start_step_greater_than_stop_step(self):
        """Test that start >= stop raises AssertionError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "10:5"),
        ):
            with pytest.raises(AssertionError, match="must be a non-empty range"):
                maybe_gpu_profile_step(policy, 7)

    def test_start_step_equal_to_stop_step(self):
        """Test that start == stop raises AssertionError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:5"),
        ):
            with pytest.raises(AssertionError, match="must be a non-empty range"):
                maybe_gpu_profile_step(policy, 5)

    def test_start_step_less_than_one(self):
        """Test that start < 1 raises AssertionError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "0:10"),
        ):
            with pytest.raises(AssertionError, match="must be >= 1"):
                maybe_gpu_profile_step(policy, 5)

    def test_negative_start_step(self):
        """Test that negative start raises AssertionError."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "-5:10"),
        ):
            with pytest.raises(AssertionError, match="must be >= 1"):
                maybe_gpu_profile_step(policy, 5)

    @patch("nemo_rl.utils.nsys.rich.print")
    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_start_profiling_in_range(self, mock_atexit_register, mock_rich_print):
        """Test that profiling starts when step is in range."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            maybe_gpu_profile_step(policy, 5)

        # Should start profiling
        policy.start_gpu_profiling.assert_called_once()
        policy.stop_gpu_profiling.assert_not_called()

        # Should set the flag
        assert hasattr(policy, "__NRL_PROFILE_STARTED")
        assert getattr(policy, "__NRL_PROFILE_STARTED") is True

        # Should print status message
        mock_rich_print.assert_called_once()
        assert "Starting GPU profiling" in str(mock_rich_print.call_args)

        # Should register exit handler
        mock_atexit_register.assert_called_once()

    @patch("nemo_rl.utils.nsys.rich.print")
    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_start_profiling_at_start_boundary(
        self, mock_atexit_register, mock_rich_print
    ):
        """Test profiling starts at the exact start step."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "3:8"),
        ):
            maybe_gpu_profile_step(policy, 3)

        policy.start_gpu_profiling.assert_called_once()
        assert getattr(policy, "__NRL_PROFILE_STARTED") is True

    @patch("nemo_rl.utils.nsys.rich.print")
    def test_continue_profiling_when_already_started(self, mock_rich_print):
        """Test that profiling doesn't restart when already started."""
        policy = MockPolicy()
        setattr(policy, "__NRL_PROFILE_STARTED", True)

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            maybe_gpu_profile_step(policy, 6)

        # Should not call start again
        policy.start_gpu_profiling.assert_not_called()
        policy.stop_gpu_profiling.assert_not_called()

        # Should not print anything
        mock_rich_print.assert_not_called()

    @patch("nemo_rl.utils.nsys.rich.print")
    def test_stop_profiling_after_range(self, mock_rich_print):
        """Test that profiling stops when step goes beyond range."""
        policy = MockPolicy()
        setattr(policy, "__NRL_PROFILE_STARTED", True)

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            maybe_gpu_profile_step(policy, 10)  # Exclusive upper bound

        # Should stop profiling
        policy.start_gpu_profiling.assert_not_called()
        policy.stop_gpu_profiling.assert_called_once()

        # Should clear the flag
        assert getattr(policy, "__NRL_PROFILE_STARTED") is False

        # Should print status message
        mock_rich_print.assert_called_once()
        assert "Stopping GPU profiling" in str(mock_rich_print.call_args)

    @patch("nemo_rl.utils.nsys.rich.print")
    def test_stop_profiling_at_stop_boundary(self, mock_rich_print):
        """Test profiling stops at the exact stop step (exclusive)."""
        policy = MockPolicy()
        setattr(policy, "__NRL_PROFILE_STARTED", True)

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "3:8"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
        ):
            maybe_gpu_profile_step(policy, 8)  # Should stop at step 8 (exclusive)

        policy.stop_gpu_profiling.assert_called_once()
        assert getattr(policy, "__NRL_PROFILE_STARTED") is False

    def test_no_action_when_step_before_range(self):
        """Test that no action is taken when step is before range."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            maybe_gpu_profile_step(policy, 3)

        policy.start_gpu_profiling.assert_not_called()
        policy.stop_gpu_profiling.assert_not_called()
        assert not hasattr(policy, "__NRL_PROFILE_STARTED")

    def test_no_action_when_step_after_range_and_not_started(self):
        """Test that no action is taken when step is after range and profiling wasn't started."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            maybe_gpu_profile_step(policy, 15)

        policy.start_gpu_profiling.assert_not_called()
        policy.stop_gpu_profiling.assert_not_called()

    @patch("nemo_rl.utils.nsys.rich.print")
    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_atexit_handler_calls_stop_profiling(
        self, mock_atexit_register, mock_rich_print
    ):
        """Test that the registered atexit handler calls stop_gpu_profiling."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            maybe_gpu_profile_step(policy, 5)

        # Verify atexit handler was registered
        mock_atexit_register.assert_called_once()

        # Get the registered function and call it
        registered_function = mock_atexit_register.call_args[0][0]
        registered_function()

        # The atexit handler should print and call stop_gpu_profiling
        # Note: We called start once during the main call, and stop once in the exit handler
        assert policy.stop_gpu_profiling.call_count == 1

        # Should have printed twice: once for start, once for exit
        assert mock_rich_print.call_count == 2
        assert "Stopping GPU profiling on exit" in str(
            mock_rich_print.call_args_list[1]
        )

    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_single_step_range(self, mock_atexit_register):
        """Test profiling with a single-step range."""
        policy = MockPolicy()

        # Step 5 should start profiling
        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:6"),
        ):
            maybe_gpu_profile_step(policy, 5)
        assert getattr(policy, "__NRL_PROFILE_STARTED") is True
        policy.start_gpu_profiling.assert_called_once()

        # Step 6 should stop profiling
        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:6"),
        ):
            maybe_gpu_profile_step(policy, 6)
        assert getattr(policy, "__NRL_PROFILE_STARTED") is False
        policy.stop_gpu_profiling.assert_called_once()

    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_profiling_sequence_full_lifecycle(self, mock_atexit_register):
        """Test a complete profiling lifecycle from start to stop."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "3:7"),
        ):
            # Before range - no action
            maybe_gpu_profile_step(policy, 1)
            assert not hasattr(policy, "__NRL_PROFILE_STARTED")

            maybe_gpu_profile_step(policy, 2)
            assert not hasattr(policy, "__NRL_PROFILE_STARTED")

            # Start of range - start profiling
            maybe_gpu_profile_step(policy, 3)
            assert getattr(policy, "__NRL_PROFILE_STARTED") is True
            policy.start_gpu_profiling.assert_called_once()

            # Within range - continue profiling (no additional calls)
            maybe_gpu_profile_step(policy, 4)
            maybe_gpu_profile_step(policy, 5)
            maybe_gpu_profile_step(policy, 6)
            policy.start_gpu_profiling.assert_called_once()  # Still only called once

            # End of range - stop profiling
            maybe_gpu_profile_step(policy, 7)
            assert getattr(policy, "__NRL_PROFILE_STARTED") is False
            policy.stop_gpu_profiling.assert_called_once()

            # After range - no additional action
            maybe_gpu_profile_step(policy, 8)
            policy.stop_gpu_profiling.assert_called_once()  # Still only called once

    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_large_step_numbers(self, mock_atexit_register):
        """Test profiling with large step numbers."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1000000:1000002"),
        ):
            maybe_gpu_profile_step(policy, 1000000)

        assert getattr(policy, "__NRL_PROFILE_STARTED") is True
        policy.start_gpu_profiling.assert_called_once()

    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_whitespace_in_environment_variables(self, mock_atexit_register):
        """Test that whitespace in environment variables is handled correctly."""
        policy = MockPolicy()

        # This should work despite whitespace
        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", " worker* "),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", " 5:10 "),
        ):
            maybe_gpu_profile_step(policy, 5)

        policy.start_gpu_profiling.assert_called_once()

    def test_policy_without_profiling_methods_fails(self):
        """Test that a policy without required methods raises AttributeError."""

        class InvalidPolicy:
            pass

        policy = InvalidPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            with pytest.raises(AttributeError):
                maybe_gpu_profile_step(policy, 5)


class TestProfilablePolicy:
    """Test cases for the ProfilablePolicy protocol."""

    def test_mock_policy_implements_protocol(self):
        """Test that our MockPolicy correctly implements the ProfilablePolicy protocol."""
        policy = MockPolicy()

        # Should have the required methods
        assert hasattr(policy, "start_gpu_profiling")
        assert hasattr(policy, "stop_gpu_profiling")
        assert callable(policy.start_gpu_profiling)
        assert callable(policy.stop_gpu_profiling)

    def test_protocol_methods_can_be_called(self):
        """Test that protocol methods can be called."""
        policy = MockPolicy()

        # Should be able to call methods without errors
        policy.start_gpu_profiling()
        policy.stop_gpu_profiling()

        # Verify calls were made
        policy.start_gpu_profiling.assert_called_once()
        policy.stop_gpu_profiling.assert_called_once()


class TestEdgeCases:
    """Test edge cases and error conditions."""

    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_exception_in_start_profiling_propagates(self, mock_atexit_register):
        """Test that exceptions in start_gpu_profiling propagate correctly."""
        policy = MockPolicy()
        policy.start_gpu_profiling.side_effect = RuntimeError("GPU not available")

        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            with pytest.raises(RuntimeError, match="GPU not available"):
                maybe_gpu_profile_step(policy, 5)

    def test_exception_in_stop_profiling_propagates(self):
        """Test that exceptions in stop_gpu_profiling propagate correctly."""
        policy = MockPolicy()
        setattr(policy, "__NRL_PROFILE_STARTED", True)
        policy.stop_gpu_profiling.side_effect = RuntimeError("Profiler error")

        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            with pytest.raises(RuntimeError, match="Profiler error"):
                maybe_gpu_profile_step(policy, 10)

    @patch("nemo_rl.utils.nsys.atexit.register")
    def test_multiple_calls_to_same_step(self, mock_atexit_register):
        """Test calling maybe_gpu_profile_step multiple times with the same step."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.rich.print"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "5:10"),
        ):
            # First call should start profiling
            maybe_gpu_profile_step(policy, 5)
            policy.start_gpu_profiling.assert_called_once()

            # Second call to same step should not call start again
            maybe_gpu_profile_step(policy, 5)
            policy.start_gpu_profiling.assert_called_once()  # Still only called once

    def test_step_zero_handling(self):
        """Test handling of step 0."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1:5"),
        ):
            # Step 0 should not trigger profiling
            maybe_gpu_profile_step(policy, 0)

        policy.start_gpu_profiling.assert_not_called()
        policy.stop_gpu_profiling.assert_not_called()

    def test_negative_step_handling(self):
        """Test handling of negative steps."""
        policy = MockPolicy()

        with (
            patch("nemo_rl.utils.nsys.NRL_NSYS_WORKER_PATTERNS", "worker*"),
            patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1:5"),
        ):
            # Negative step should not trigger profiling
            maybe_gpu_profile_step(policy, -5)

        policy.start_gpu_profiling.assert_not_called()
        policy.stop_gpu_profiling.assert_not_called()


def test_apply_nsys_extra_options_overrides_and_null_removes():
    """User keys override defaults in place; a None (JSON null) value removes the key."""
    cfg = {"t": "cuda", "cuda-graph-trace": "node"}
    out = apply_nsys_extra_options(
        cfg, {"t": "cuda-sw,nvtx", "cuda-graph-trace": None, "cpuctxsw": "none"}
    )
    assert out is cfg
    assert cfg == {"t": "cuda-sw,nvtx", "cpuctxsw": "none"}


def test_apply_nsys_extra_options_null_for_absent_key_is_noop():
    """Removing a key that is not set is a no-op."""
    cfg = {"t": "cuda"}
    assert apply_nsys_extra_options(cfg, {"cuda-graph-trace": None}) == {"t": "cuda"}


def test_build_inner_nsight_config_exact_defaults():
    """Inner-worker analogue of the outer key-set test: pins the default flags."""
    with (
        patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "2:5"),
        patch("nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {}),
    ):
        cfg = build_inner_nsight_config()
    assert cfg == {
        "t": "cuda,cudnn,cublas,nvtx",
        "o": "'vllm_tp_worker_2:5_%p'",
        "stop-on-exit": "true",
        "s": "none",
        "capture-range": "cudaProfilerApi",
        "capture-range-end": "stop",
        "cuda-graph-trace": "node",
        "wait": "primary",
    }


def test_build_inner_nsight_config_applies_extra_options():
    """NRL_NSYS_EXTRA_OPTIONS overrides and null removal reach the inner config."""
    with (
        patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"),
        patch(
            "nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS",
            {"t": "cuda-sw,nvtx", "cuda-graph-trace": None},
        ),
    ):
        cfg = build_inner_nsight_config()
    assert cfg["t"] == "cuda-sw,nvtx"
    assert "cuda-graph-trace" not in cfg


def test_build_inner_nsight_config_does_not_mutate_module_options():
    """Each call returns a fresh dict and leaves the parsed module options intact."""
    extras = {"t": "cuda-sw,nvtx", "cuda-graph-trace": None}
    with (
        patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"),
        patch("nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", extras),
    ):
        first = build_inner_nsight_config()
        second = build_inner_nsight_config()
    assert first == second and first is not second
    assert extras == {"t": "cuda-sw,nvtx", "cuda-graph-trace": None}


@pytest.mark.parametrize("flag", ["gpu-metrics-devices", "gpu-metrics-device"])
def test_worker_gpu_metrics_flag(flag):
    """Only the "worker" value of either flag spelling requests per-worker GPU metrics."""
    with patch("nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {flag: "worker"}):
        assert worker_gpu_metrics_flag() == flag
    with patch("nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {flag: "all"}):
        assert worker_gpu_metrics_flag() is None


def test_apply_nsys_extra_options_leaves_worker_gpu_metrics_unset():
    """ "worker" is resolved per worker at creation; any other value passes through."""
    cfg = apply_nsys_extra_options(
        {}, {"gpu-metrics-devices": "worker", "cuda-memory-usage": "true"}
    )
    assert cfg == {"cuda-memory-usage": "true"}
    cfg = apply_nsys_extra_options({}, {"gpu-metrics-devices": "all"})
    assert cfg == {"gpu-metrics-devices": "all"}


def test_set_worker_gpu_metrics_device():
    """The flag is set to the GPU Ray assigned to the worker's placement-group bundle."""
    pg = object()
    cfg = {"t": "cuda"}
    with (
        patch(
            "nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS",
            {"gpu-metrics-devices": "worker"},
        ),
        patch(
            "nemo_rl.distributed.virtual_cluster.get_bundle_gpu_id", return_value=3
        ) as get_gpu,
    ):
        set_worker_gpu_metrics_device(cfg, pg, 7)
    get_gpu.assert_called_once_with(pg, 7)
    assert cfg == {"t": "cuda", "gpu-metrics-devices": "3"}


def test_set_worker_gpu_metrics_device_noop_without_request():
    """Without "worker" nothing is probed and the config is unchanged."""
    cfg = {"t": "cuda"}
    with (
        patch("nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {}),
        patch("nemo_rl.distributed.virtual_cluster.get_bundle_gpu_id") as get_gpu,
    ):
        set_worker_gpu_metrics_device(cfg, object(), 0)
    get_gpu.assert_not_called()
    assert cfg == {"t": "cuda"}


@pytest.mark.parametrize("per_worker", [True, False])
def test_build_inner_nsight_config_worker_gpu_metrics_marker(per_worker):
    """The inner config keeps "worker" as a marker only when the executor resolves it."""
    with (
        patch("nemo_rl.utils.nsys.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"),
        patch(
            "nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS",
            {"gpu-metrics-devices": "worker", "cuda-memory-usage": "true"},
        ),
    ):
        cfg = build_inner_nsight_config(gpu_metrics_per_worker=per_worker)
    assert cfg["cuda-memory-usage"] == "true"
    assert cfg.get("gpu-metrics-devices") == ("worker" if per_worker else None)


_NSYS_ENV_VARS = (
    "NRL_NSYS_WORKER_PATTERNS",
    "NRL_NSYS_PROFILE_STEP_RANGE",
    "NRL_NSYS_EXTRA_OPTIONS",
)


@pytest.fixture
def unset_nsys(monkeypatch):
    """Start without nsys settings and restore whatever configure_nsys changes."""
    for name in _NSYS_ENV_VARS:
        # setenv first so that monkeypatch removes the value configure_nsys sets.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(nsys, "NRL_NSYS_WORKER_PATTERNS", "")
    monkeypatch.setattr(nsys, "NRL_NSYS_PROFILE_STEP_RANGE", "")
    monkeypatch.setattr(nsys, "NRL_NSYS_EXTRA_OPTIONS", {})
    patch_nsight_file = Mock()
    monkeypatch.setattr("nemo_rl._patch_nsight_file", patch_nsight_file)
    return patch_nsight_file


def test_configure_nsys_none_keeps_the_environment_settings(unset_nsys, monkeypatch):
    monkeypatch.setenv("NRL_NSYS_WORKER_PATTERNS", "*policy*")

    configure_nsys(None)

    assert os.environ["NRL_NSYS_WORKER_PATTERNS"] == "*policy*"
    assert "NRL_NSYS_PROFILE_STEP_RANGE" not in os.environ
    assert nsys.NRL_NSYS_WORKER_PATTERNS == ""
    unset_nsys.assert_not_called()


def test_configure_nsys_sets_the_settings_workers_read(unset_nsys):
    """The driver builds worker nsight configs from the config's values."""
    configure_nsys(
        NsysConfig(
            worker_patterns=["*policy*", " *vllm* "],
            start_step=2,
            stop_step=4,
            extra_options={"cuda-memory-usage": "true", "cuda-graph-trace": None},
        )
    )

    # Ray workers get these through the driver env that init_ray() passes on.
    assert os.environ["NRL_NSYS_WORKER_PATTERNS"] == "*policy*,*vllm*"
    assert os.environ["NRL_NSYS_PROFILE_STEP_RANGE"] == "2:4"
    assert json.loads(os.environ["NRL_NSYS_EXTRA_OPTIONS"]) == {
        "cuda-memory-usage": "true",
        "cuda-graph-trace": None,
    }
    unset_nsys.assert_called_once_with()

    nsight = get_nsight_config_if_pattern_matches("megatron_policy_worker")["nsight"]
    assert nsight["o"] == "'megatron_policy_worker_2:4_%p'"
    assert nsight["cuda-memory-usage"] == "true"
    assert "cuda-graph-trace" not in nsight
    assert get_nsight_config_if_pattern_matches("critic_worker") == {}


def test_configure_nsys_without_extra_options_leaves_the_variable_unset(unset_nsys):
    configure_nsys(NsysConfig(worker_patterns=["*policy*"], start_step=1, stop_step=2))

    assert "NRL_NSYS_EXTRA_OPTIONS" not in os.environ
    assert nsys.NRL_NSYS_EXTRA_OPTIONS == {}


@pytest.mark.parametrize("name", _NSYS_ENV_VARS)
def test_configure_nsys_rejects_config_and_environment_together(
    unset_nsys, monkeypatch, name
):
    monkeypatch.setenv(name, "x")

    with pytest.raises(ValueError, match=name):
        configure_nsys(
            NsysConfig(worker_patterns=["*policy*"], start_step=1, stop_step=2)
        )

    assert nsys.NRL_NSYS_WORKER_PATTERNS == ""
    unset_nsys.assert_not_called()


def test_nsys_config_rejects_patterns_and_ranges_the_variables_cannot_carry():
    with pytest.raises(ValidationError, match="without commas"):
        NsysConfig(worker_patterns=["*policy*,*vllm*"], start_step=1, stop_step=2)
    with pytest.raises(ValidationError, match="without commas"):
        NsysConfig(worker_patterns=["*policy*", " "], start_step=1, stop_step=2)
    with pytest.raises(ValidationError, match="must be greater than"):
        NsysConfig(worker_patterns=["*policy*"], start_step=3, stop_step=3)
    NsysConfig(worker_patterns=["*policy*"], start_step=3, stop_step=4)


# Launchers whose algorithms do not profile training steps.
_LAUNCHERS_WITHOUT_NSYS = {
    "examples/nemo_gym/prefetch_venvs.py",
    "examples/run_eval.py",
    "examples/run_vlm_mpo.py",
}


def test_launchers_apply_the_nsys_config_before_init_ray():
    """A launcher that skips configure_nsys silently ignores the config's nsys section."""
    root = Path(__file__).resolve().parents[3]
    launchers = [
        *(root / "examples").glob("*.py"),
        *(root / "examples" / "nemo_gym").glob("*.py"),
        root / "nemo_rl/algorithms/single_controller_utils/entrypoint_utils.py",
    ]
    without_nsys = set()
    for path in launchers:
        call_lines: dict[str, list[int]] = {"init_ray": [], "configure_nsys": []}
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in call_lines
            ):
                call_lines[node.func.id].append(node.lineno)
        if not call_lines["init_ray"]:
            continue
        if not call_lines["configure_nsys"]:
            without_nsys.add(path.relative_to(root).as_posix())
            continue
        assert min(call_lines["configure_nsys"]) < min(call_lines["init_ray"]), path

    assert without_nsys == _LAUNCHERS_WITHOUT_NSYS
