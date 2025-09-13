"""
Utility functions for the evaluation framework.
"""

import os
import json
from typing import Dict, Any, List
from dotenv import load_dotenv
from langsmith import Client
from openai import OpenAI
from langsmith import wrappers


def load_environment():
    """Load environment variables from .env file."""
    load_dotenv()


def get_langsmith_client() -> Client:
    """Get configured LangSmith client."""
    return Client()


def get_openai_client() -> OpenAI:
    """Get configured OpenAI client wrapped for LangSmith tracing."""
    return wrappers.wrap_openai(OpenAI())


def create_dataset_from_examples(client: Client, dataset_name: str, description: str, examples: List[Dict[str, Any]]) -> str:
    """Create a LangSmith dataset from examples."""
    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description=description
    )
    
    client.create_examples(dataset_id=dataset.id, examples=examples)
    return dataset.id


def run_evaluation_experiment(
    client: Client,
    target_function,
    dataset_id: str,
    evaluators: List[Any],
    experiment_prefix: str = "evaluation",
    max_concurrency: int = 2
) -> Any:
    """Run a complete evaluation experiment."""
    return client.evaluate(
        target_function,
        data=dataset_id,
        evaluators=evaluators,
        experiment_prefix=experiment_prefix,
        max_concurrency=max_concurrency
    )


def print_evaluation_summary(results: Any):
    """Print a summary of evaluation results."""
    print("Evaluation completed successfully!")
    print(f"Experiment results: {results}")
    
    if hasattr(results, 'experiment_id'):
        print(f"\nView your results in LangSmith: https://smith.langchain.com/experiments/{results.experiment_id}")


def validate_environment():
    """Validate that required environment variables are set."""
    required_vars = ["LANGSMITH_API_KEY", "OPENAI_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        raise ValueError(f"Missing required environment variables: {missing_vars}")
    
    return True
