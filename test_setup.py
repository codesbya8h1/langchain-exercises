"""
Test script to verify the evaluation framework setup.
"""

import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test that all modules can be imported."""
    try:
        from evaluation_framework.base import BaseEvaluator, BaseDataset, EvaluationResult
        from evaluation_framework.utils import load_environment, validate_environment
        from evaluation_framework.settings import settings
        from evaluation_framework.suggestion_improvement_evaluation.relevancy_evaluator import create_relevancy_evaluator
        print("✅ All imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_dataset_loading():
    """Test that the dataset can be loaded."""
    try:
        from evaluation_framework.base import BaseDataset
        dataset = BaseDataset("evaluation_framework/datasets/gen_z_professional_improvement.csv")
        examples = dataset.get_examples()
        print(f"✅ Dataset loaded successfully with {len(examples)} examples")
        return True
    except Exception as e:
        print(f"❌ Dataset loading error: {e}")
        return False

def test_evaluator_creation():
    """Test that evaluators can be created."""
    try:
        from evaluation_framework.suggestion_improvement_evaluation.relevancy_evaluator import create_relevancy_evaluator
        evaluator = create_relevancy_evaluator()
        print("✅ Relevancy evaluator created successfully")
        return True
    except Exception as e:
        print(f"❌ Evaluator creation error: {e}")
        return False

def test_target_function_creation():
    """Test that target functions can be created."""
    try:
        # Test that we can create a simple target function
        def simple_target(inputs):
            return {"suggested_text": "test"}
        target = simple_target
        print("✅ Simple target function created successfully")
        return True
    except Exception as e:
        print(f"❌ Target function creation error: {e}")
        return False

def main():
    """Run all tests."""
    print("=== Evaluation Framework Setup Test ===\n")
    
    tests = [
        ("Import Test", test_imports),
        ("Dataset Loading Test", test_dataset_loading),
        ("Evaluator Creation Test", test_evaluator_creation),
        ("Target Function Creation Test", test_target_function_creation)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"Running {test_name}...")
        if test_func():
            passed += 1
        print()
    
    print(f"=== Test Results: {passed}/{total} tests passed ===")
    
    if passed == total:
        print("🎉 All tests passed! The framework is ready to use.")
        print("\nTo run the relevancy evaluation:")
        print("uv run run_relevancy_evaluation.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
