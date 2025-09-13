"""
Main script to run the LangChain-based relevancy evaluation exercise.
Demonstrates the benefits of using LangChain framework.
"""

import os
import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from evaluation_framework.base import BaseDataset
from evaluation_framework.utils import (
    load_environment, 
    get_langsmith_client, 
    create_dataset_from_examples,
    run_evaluation_experiment,
    print_evaluation_summary,
    validate_environment
)
from evaluation_framework.suggestion_improvement_evaluation.relevancy_evaluator import create_relevancy_evaluator
from evaluation_framework.results_exporter import export_results_to_csv
from evaluation_framework.settings import settings


class GenZProfessionalDataset(BaseDataset):
    """Dataset for Gen Z slang to professional text improvement."""
    
    def __init__(self):
        super().__init__("evaluation_framework/datasets/gen_z_professional_improvement.csv")


def main():
    """Run the LangChain-based relevancy evaluation exercise."""
    print("=== LangChain Relevancy Evaluation Exercise ===\n")
    
    try:
        # Load environment and validate
        load_environment()
        validate_environment()
        print("✅ Environment validated successfully")
        
        # Initialize clients
        print("Initializing clients...")
        langsmith_client = get_langsmith_client()
        print("✅ LangSmith client initialized")
        
        # Load dataset
        print("Loading dataset...")
        dataset = GenZProfessionalDataset()
        examples = dataset.get_examples()
        print(f"✅ Loaded {len(examples)} examples from dataset")
        
        # Create LangSmith dataset with unique name
        print("Creating LangSmith dataset...")
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_name = f"Gen Z Professional Improvement Dataset {timestamp}"
        
        dataset_id = create_dataset_from_examples(
            client=langsmith_client,
            dataset_name=dataset_name,
            description="Dataset for evaluating professional text improvement suggestions",
            examples=examples
        )
        print(f"✅ Created LangSmith dataset: {dataset_id}")
        
        # Create evaluator (no target function needed since we have reference outputs)
        print("Setting up evaluator...")
        relevancy_evaluator = create_relevancy_evaluator()
        print("✅ Evaluator created")
        
        # Create a simple target function that returns reference outputs for evaluation
        def target_function(inputs):
            """Simple target function that returns the reference suggested text for evaluation."""
            # Find the corresponding reference text from our dataset
            for example in examples:
                if example.get("inputs", {}).get("original_text") == inputs.get("original_text"):
                    return {"suggested_text": example.get("outputs", {}).get("suggested_text", "")}
            return {"suggested_text": "No reference found"}
        
        # Run evaluation
        print("Starting evaluation...")
        results = run_evaluation_experiment(
            client=langsmith_client,
            target_function=target_function,
            dataset_id=dataset_id,
            evaluators=[relevancy_evaluator],
            experiment_prefix="langchain-relevancy-evaluation",
            max_concurrency=settings.MAX_CONCURRENCY
        )
        
        # Print results
        print_evaluation_summary(results)
        
        # Export results to CSV
        print("\nExporting results to CSV...")
        csv_path, summary_path = export_results_to_csv(
            results=results,
            experiment_name="langchain-relevancy-evaluation",
            output_dir="output",
            include_metadata=True
        )
        
        print("\n=== Exercise Completed Successfully! ===")
        print("📊 Results saved to:")
        print(f"• CSV file: {csv_path}")
        print(f"• Summary: {summary_path}")
        print("\n🌐 View detailed results in LangSmith UI:")
        if hasattr(results, 'experiment_id'):
            print(f"https://smith.langchain.com/experiments/{results.experiment_id}")
        
    except Exception as e:
        print(f"❌ Error running evaluation: {e}")
        print("Please check your API keys and try again.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
