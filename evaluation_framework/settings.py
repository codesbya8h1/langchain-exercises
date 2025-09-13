"""
Configuration settings for the evaluation framework.
"""

import os
from typing import Dict, Any


class Settings:
    """Application settings."""
    
    # API Keys
    LANGSMITH_API_KEY: str = os.getenv("LANGSMITH_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # Model Settings
    DEFAULT_MODEL: str = "gpt-4o-mini"
    EVALUATION_MODEL: str = "gpt-4o-mini"
    TEMPERATURE: float = 0.1
    
    # Evaluation Settings
    MAX_CONCURRENCY: int = 2
    DEFAULT_EXPERIMENT_PREFIX: str = "evaluation"
    
    # File Paths
    DATASETS_DIR: str = "evaluation_framework/datasets"
    PROMPTS_DIR: str = "evaluation_framework/prompts"
    
    # LangSmith Settings
    LANGSMITH_TRACING: bool = os.getenv("LANGSMITH_TRACING", "true").lower() == "true"
    LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "evaluation-framework")
    
    @classmethod
    def validate(cls) -> bool:
        """Validate that all required settings are present."""
        if not cls.LANGSMITH_API_KEY:
            raise ValueError("LANGSMITH_API_KEY is required")
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required")
        return True
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert settings to dictionary."""
        return {
            "default_model": cls.DEFAULT_MODEL,
            "evaluation_model": cls.EVALUATION_MODEL,
            "temperature": cls.TEMPERATURE,
            "max_concurrency": cls.MAX_CONCURRENCY,
            "langsmith_tracing": cls.LANGSMITH_TRACING,
            "langsmith_project": cls.LANGSMITH_PROJECT
        }


# Global settings instance
settings = Settings()
