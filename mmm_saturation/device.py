"""Detect and configure the TensorFlow device used for Meridian MCMC."""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


class GpuUnavailableError(RuntimeError):
    """Raised when a GPU is required but TensorFlow cannot see one."""


def _tensorflow():
    import tensorflow as tf

    return tf


def gpu_setup_hint() -> str:
    """Return OS-specific steps for making Meridian see a CUDA GPU."""
    if sys.platform == "win32":
        return (
            "Native Windows TensorFlow 2.11+ cannot use NVIDIA CUDA. "
            "This repo's current Windows venv is CPU-only even if nvidia-smi "
            "shows an RTX 3050. Use WSL2 Ubuntu, then: "
            "python3 -m pip install -r requirements-gpu.txt "
            "and rerun the GPU check. See README 'GPU setup'."
        )
    return (
        "Install NVIDIA drivers plus a CUDA-enabled TensorFlow build: "
        "python3 -m pip install -r requirements-gpu.txt "
        "then rerun: python -m mmm_saturation.device"
    )


def list_physical_gpus() -> list[str]:
    """Return TensorFlow physical GPU device names (may be empty)."""
    tf = _tensorflow()
    return [device.name for device in tf.config.list_physical_devices("GPU")]


def configure_compute_device(
    *,
    prefer_gpu: bool = True,
    require_gpu: bool = False,
) -> str:
    """Log visible devices, enable GPU memory growth, and return 'gpu' or 'cpu'.

    If TensorFlow sees GPUs and prefer_gpu is True, MCMC uses GPU. Otherwise
    training stays on CPU. require_gpu=True raises instead of falling back.
    """
    tf = _tensorflow()
    gpus = tf.config.list_physical_devices("GPU")
    names = [device.name for device in gpus]
    logger.info(
        "TensorFlow %s | CUDA build=%s | GPUs=%s",
        tf.__version__,
        tf.test.is_built_with_cuda(),
        names or "none",
    )

    if prefer_gpu and gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                logger.warning("Could not enable GPU memory growth on %s: %s", gpu.name, exc)
        logger.info("Meridian MCMC will use GPU: %s", names)
        return "gpu"

    if require_gpu:
        raise GpuUnavailableError(
            "require_gpu=True but TensorFlow sees no GPU. " + gpu_setup_hint()
        )

    logger.warning("No GPU visible to TensorFlow. Meridian MCMC will use CPU.")
    logger.warning(gpu_setup_hint())
    return "cpu"


def main() -> int:
    """Print detected devices without running MCMC."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = configure_compute_device()
    print("compute_device:", device)
    print("gpus:", list_physical_gpus() or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
