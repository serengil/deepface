"""GPU sessions must wait for the process-wide CUDA preload to finish."""

import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import patch

from deepface.commons import onnx_utils


class ConcurrentPreloadTests(unittest.TestCase):
    def test_second_gpu_session_waits_for_preload(self):
        preload_started = Event()
        release_preload = Event()
        second_provider_lookup = Event()
        session_started = Event()
        counts_lock = Lock()
        provider_lookups = 0
        preload_calls = 0
        sessions = []

        def providers():
            nonlocal provider_lookups
            with counts_lock:
                provider_lookups += 1
                if provider_lookups == 2:
                    second_provider_lookup.set()
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def preload():
            nonlocal preload_calls
            preload_calls += 1
            preload_started.set()
            if not release_preload.wait(timeout=5):
                raise RuntimeError("test did not release CUDA preload")

        def session(*args, **kwargs):
            sessions.append(release_preload.is_set())
            session_started.set()
            return object()

        runtime = SimpleNamespace(
            get_available_providers=providers,
            SessionOptions=SimpleNamespace,
            preload_dlls=preload,
            InferenceSession=session,
        )

        def build():
            return onnx_utils.build_session("model.onnx", "https://example.com/model.onnx")

        with (
            patch.dict(sys.modules, {"onnxruntime": runtime}),
            patch.dict(os.environ, {onnx_utils.PROVIDERS_ENV_VAR: "cuda,cpu"}),
            patch.object(onnx_utils, "_cuda_libraries_preloaded", False),
            patch.object(onnx_utils.weight_utils, "download_weights_if_necessary",
                         return_value="model.onnx"),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            first = executor.submit(build)
            try:
                self.assertTrue(preload_started.wait(timeout=2))
                second = executor.submit(build)
                self.assertTrue(second_provider_lookup.wait(timeout=2))
                self.assertFalse(session_started.wait(timeout=0.2),
                                 "a GPU session started while preload_dlls was still running")
            finally:
                release_preload.set()
            first.result(timeout=3)
            second.result(timeout=3)

        self.assertEqual(preload_calls, 1)
        self.assertEqual(sessions, [True, True])


if __name__ == "__main__":
    unittest.main()
