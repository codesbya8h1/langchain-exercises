"""
Base classes and interfaces for the evaluation framework.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import pandas as pd


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    score: float
    reasoning: str
    metadata: Optional[Dict[str, Any]] = None


class BaseEvaluator(ABC):
    """Abstract base class for all evaluators."""
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
    
    @abstractmethod
    def evaluate(self, inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> EvaluationResult:
        """Evaluate the outputs against reference outputs."""
        pass
    
    def __call__(self, inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """Make the evaluator callable."""
        result = self.evaluate(inputs, outputs, reference_outputs)
        return {
            "score": result.score,
            "reasoning": result.reasoning,
            "metadata": result.metadata or {}
        }


class BaseDataset:
    """Base class for dataset management."""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.data: Optional[pd.DataFrame] = None
    
    def load(self) -> pd.DataFrame:
        """Load dataset from file."""
        if self.data is None:
            self.data = pd.read_csv(self.file_path)
        return self.data
    
    def get_examples(self) -> List[Dict[str, Any]]:
        """Get examples in the format expected by LangSmith."""
        df = self.load()
        examples = []
        
        for _, row in df.iterrows():
            example = {
                "inputs": {
                    "original_text": row["original_text"],
                    "reasoning_text": row["reasoning_text"]
                },
                "outputs": {
                    "suggested_text": row["suggested_text"]
                }
            }
            examples.append(example)
        
        return examples


class BaseTargetFunction:
    """Base class for target functions (LLM applications)."""
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
    
    @abstractmethod
    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the target function."""
        pass
