import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mmm_saturation.device import GpuUnavailableError, configure_compute_device


def _fake_tf(*, gpus, cuda=True):
    gpu_devices = [SimpleNamespace(name=name) for name in gpus]

    class _Config:
        @staticmethod
        def list_physical_devices(kind):
            return gpu_devices if kind == "GPU" else []

        class experimental:
            @staticmethod
            def set_memory_growth(device, enabled):
                return None

    class _Test:
        @staticmethod
        def is_built_with_cuda():
            return cuda

    return SimpleNamespace(
        __version__="2.20.0-test",
        config=_Config,
        test=_Test,
    )


class DeviceConfigTest(unittest.TestCase):
    def test_uses_gpu_when_tensorflow_sees_one(self):
        tf = _fake_tf(gpus=["/physical_device:GPU:0"])
        with patch("mmm_saturation.device._tensorflow", return_value=tf):
            self.assertEqual(configure_compute_device(), "gpu")

    def test_falls_back_to_cpu_when_no_gpu(self):
        tf = _fake_tf(gpus=[], cuda=False)
        with patch("mmm_saturation.device._tensorflow", return_value=tf):
            self.assertEqual(configure_compute_device(), "cpu")

    def test_require_gpu_raises_without_device(self):
        tf = _fake_tf(gpus=[], cuda=False)
        with patch("mmm_saturation.device._tensorflow", return_value=tf):
            with self.assertRaises(GpuUnavailableError):
                configure_compute_device(require_gpu=True)


if __name__ == "__main__":
    unittest.main()
