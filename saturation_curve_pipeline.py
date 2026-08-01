"""Backward-compatible wrapper. Prefer `run_pipeline.py` or the notebook."""

from mmm_saturation.pipeline import run_mock_pipeline as run_pipeline

__all__ = ["run_pipeline"]

if __name__ == "__main__":
    from mmm_saturation.pipeline import run_mock_pipeline

    results = run_mock_pipeline()
    print(results["response_curves"].head())
