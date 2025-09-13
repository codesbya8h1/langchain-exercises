"""
Suggestion improvement evaluation module.

This module contains evaluators and target functions for evaluating
text improvement suggestions, particularly for professional communication.
Uses LangChain framework for better error handling and consistency.
"""

from .relevancy_evaluator import RelevancyEvaluator, create_relevancy_evaluator

__all__ = [
    "RelevancyEvaluator",
    "create_relevancy_evaluator"
]
