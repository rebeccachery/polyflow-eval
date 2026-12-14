"""Model evaluation: adapters, metrics, runner and run comparison."""

from polyflow_eval.evaluation.adapters import (
    BaselineAdapter,
    CallableAdapter,
    ModelAdapter,
    PrecomputedAdapter,
    Prediction,
    validate_output,
)
from polyflow_eval.evaluation.compare import IncomparableRunsError, compare_runs
from polyflow_eval.evaluation.http_adapter import EndpointError, HTTPEndpointAdapter
from polyflow_eval.evaluation.metrics import (
    Normalization,
    char_error_rate,
    classification_report,
    word_error_rate,
)
from polyflow_eval.evaluation.runner import (
    EvalConfig,
    EvalRun,
    UnreviewedDataError,
    load_run,
    run_evaluation,
    write_run,
)

__all__ = [
    "BaselineAdapter",
    "CallableAdapter",
    "EvalConfig",
    "EndpointError",
    "EvalRun",
    "HTTPEndpointAdapter",
    "IncomparableRunsError",
    "ModelAdapter",
    "Normalization",
    "PrecomputedAdapter",
    "Prediction",
    "UnreviewedDataError",
    "char_error_rate",
    "classification_report",
    "compare_runs",
    "load_run",
    "run_evaluation",
    "validate_output",
    "word_error_rate",
    "write_run",
]
