# LangChain Evaluation Framework

A modular framework for creating and running LLM evaluations using LangSmith, with a focus on professional communication improvement.

## Project Structure

```
langchain-exercises/
├── .venv/                         # Shared virtual environment
├── evaluation_framework/           # Core evaluation framework
│   ├── base.py                    # Base classes and interfaces
│   ├── utils.py                   # Utility functions
│   ├── settings.py                # Configuration settings
│   ├── prompts/                   # Evaluation prompts
│   │   └── relevancy_prompts.py
│   ├── datasets/                  # Sample datasets
│   │   └── gen_z_professional_improvement.csv
│   └── suggestion_improvement_evaluation/
│       └── relevancy_evaluator.py
├── langsmith_example/             # Original LangSmith example
│   ├── main.py
│   └── README.md
├── run_relevancy_evaluation.py    # Original evaluation script
├── run_langchain_evaluation.py    # LangChain evaluation script (recommended)
├── test_setup.py                  # Setup verification script
├── output/                        # CSV export directory
├── pyproject.toml                 # Dependencies (UV managed)
├── uv.lock                        # Locked dependency versions
├── sample.env                     # Environment variables template
└── README.md                      # This file
```

## Features

- **Modular Framework**: Reusable components for different evaluation types
- **Professional Communication Focus**: Specialized for evaluating text improvement suggestions
- **Gen Z Slang Dataset**: Sample dataset with informal to professional text improvements
- **Custom Evaluators**: Relevancy evaluation with custom LangChain-based evaluator
- **LangChain Integration**: Modern LangChain framework for better error handling and consistency
- **CSV Export**: Automatic export of evaluation results to CSV files for local analysis
- **UV Dependency Management**: Fast, modern Python package management

## LangChain Framework Benefits

The framework now includes both original and LangChain-based implementations:

### LangChain Advantages:
- ✅ **Built-in Error Handling**: Automatic retries and timeout management
- ✅ **Consistent Interfaces**: Standardized across all LLM providers
- ✅ **Better Prompt Management**: Template-based prompt handling
- ✅ **Built-in Evaluators**: Pre-tested evaluation methods
- ✅ **Provider Agnostic**: Easy switching between OpenAI, Anthropic, etc.
- ✅ **Chain Composition**: Easy to build complex workflows
- ✅ **Future-Proofing**: Easy to add new features and providers

## Setup Instructions

### 1. Install Dependencies

This project uses [UV](https://github.com/astral-sh/uv) for fast dependency management:

```bash
# Install UV if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
uv sync
```

### 2. Configure API Keys

1. Copy the sample environment file:
   ```bash
   cp sample.env .env
   ```

2. Edit the `.env` file and add your API keys:
   ```bash
   LANGSMITH_API_KEY=your_actual_langsmith_api_key_here
   OPENAI_API_KEY=your_actual_openai_api_key_here
   ```

### 3. Run the Relevancy Evaluation

Execute the main evaluation script:

```bash
uv run run_relevancy_evaluation.py
```

## What the Relevancy Evaluation Does

The script evaluates how well AI-generated professional text improvements address the reasoning provided for why original text is unsuitable for professional environments.

### Dataset
- **5 examples** of Gen Z slang text
- **Reasoning** explaining why each text is unprofessional
- **Reference suggestions** for professional alternatives

### Evaluation Process
1. **Dataset**: Uses pre-existing professional text improvements from the dataset
2. **Relevancy Evaluator**: Assesses how well suggestions address the provided reasoning
3. **LangSmith Integration**: Tracks and visualizes evaluation results

### Sample Data
| Original Text | Reasoning | Suggested Text |
|---------------|-----------|----------------|
| "yo this meeting is gonna be lit fr" | Contains informal slang | "This meeting will be very productive and engaging." |
| "bruh that presentation was straight fire" | Uses slang terms | "The presentation was excellent and very impressive." |

## Framework Components

### Base Classes (`evaluation_framework/base.py`)
- `BaseEvaluator`: Abstract base for all evaluators
- `BaseDataset`: Base class for dataset management
- `BaseTargetFunction`: Base class for LLM applications
- `EvaluationResult`: Container for evaluation results

### Utilities (`evaluation_framework/utils.py`)
- Environment setup and validation
- LangSmith and OpenAI client initialization
- Dataset creation and evaluation execution

### Settings (`evaluation_framework/settings.py`)
- Centralized configuration
- Model and API settings
- Environment variable management

### Prompts (`evaluation_framework/prompts/`)
- `relevancy_prompts.py`: Prompts for relevancy evaluation
- Professional improvement prompts
- Custom evaluation prompts

## Customization

### Adding New Evaluators
1. Create a new evaluator class inheriting from `BaseEvaluator`
2. Implement the `evaluate` method
3. Add to the appropriate evaluation module

### Adding New Datasets
1. Create CSV file in `evaluation_framework/datasets/`
2. Create dataset class inheriting from `BaseDataset`
3. Implement `get_examples` method

### Adding New Target Functions
1. Create target function class inheriting from `BaseTargetFunction`
2. Implement the `__call__` method
3. Add to appropriate evaluation module

## Examples

### Original LangSmith Example
```bash
uv run langsmith_example/main.py
```

### Relevancy Evaluation (Original)
```bash
uv run run_relevancy_evaluation.py
```

### LangChain Relevancy Evaluation (Recommended)
```bash
uv run run_langchain_evaluation.py
```

### Test Setup
```bash
uv run test_setup.py
```

## CSV Export Feature

Both evaluation scripts automatically export results to CSV files in the `output/` directory:

### Generated Files:
- **`{experiment_name}_{timestamp}.csv`** - Detailed evaluation results
- **`{experiment_name}_summary_{timestamp}.json`** - Summary report with statistics

### CSV Columns:
- `example_id` - Example number
- `timestamp` - When the evaluation was run
- `original_text` - Input text to be improved
- `reasoning_text` - Reasoning for improvement
- `suggested_text` - Generated professional text
- `reference_suggested_text` - Reference professional text
- `relevancy_evaluator_score` - Relevancy score (0.0-1.0)
- `relevancy_evaluator_reasoning` - Evaluation reasoning
- `metadata_*` - Additional metadata columns

### Benefits:
- **Local Analysis**: Analyze results without internet connection
- **Data Persistence**: Keep historical evaluation records
- **Easy Integration**: Import into Excel, pandas, or other tools
- **Version Control**: Track evaluation improvements over time

## Troubleshooting

### Common Issues
1. **Missing API Keys**: Ensure both `LANGSMITH_API_KEY` and `OPENAI_API_KEY` are set
2. **Import Errors**: Run `uv sync` to install dependencies
3. **Dataset Not Found**: Check that CSV files are in the correct `datasets/` directory
4. **Evaluation Errors**: Check LangSmith API connectivity and OpenAI API status

### Error Messages
- `"Missing required environment variables"`: Check your `.env` file
- `"Error in target function"`: Usually indicates OpenAI API issues
- `"Error in relevancy evaluation"`: Check LangSmith API connectivity

## Dependencies

- `langsmith`: LangSmith SDK for evaluation tracking
- `openai`: OpenAI API client
- `openevals`: Prebuilt evaluators
- `pandas`: Data manipulation for CSV datasets
- `python-dotenv`: Environment variable management

## Next Steps

- Add more evaluation types (correctness, helpfulness, etc.)
- Create additional datasets for different domains
- Implement custom evaluators for specific use cases
- Add evaluation result analysis and reporting

## Resources

- [LangSmith Documentation](https://docs.langchain.com/langsmith/)
- [OpenEvals Package](https://github.com/langchain-ai/openevals)
- [UV Package Manager](https://github.com/astral-sh/uv)
- [OpenAI API Documentation](https://platform.openai.com/docs)
