"""
Evaluation Framework for LangSmith-based LLM evaluations.

This framework provides a modular structure for creating and running
various types of LLM evaluations using LangSmith.
"""

from .base import BaseEvaluator, BaseDataset, BaseTargetFunction, EvaluationResult
from .utils import (
    load_environment,
    get_langsmith_client,
    get_openai_client,
    create_dataset_from_examples,
    run_evaluation_experiment,
    print_evaluation_summary,
    validate_environment
)
from .results_exporter import ResultsExporter, export_results_to_csv
from .settings import settings

__version__ = "0.1.0"
__all__ = [
    "BaseEvaluator",
    "BaseDataset", 
    "BaseTargetFunction",
    "EvaluationResult",
    "load_environment",
    "get_langsmith_client",
    "get_openai_client",
    "create_dataset_from_examples",
    "run_evaluation_experiment",
    "print_evaluation_summary",
    "validate_environment",
    "ResultsExporter",
    "export_results_to_csv",
    "settings"
]
