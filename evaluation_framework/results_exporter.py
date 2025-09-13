"""
Results exporter for saving evaluation results to CSV files.
"""

import os
import csv
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
import pandas as pd


class ResultsExporter:
    """Export evaluation results to CSV files."""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def export_evaluation_results(
        self, 
        results: Any, 
        experiment_name: str = "evaluation",
        include_metadata: bool = True
    ) -> str:
        """
        Export evaluation results to CSV file.
        
        Args:
            results: LangSmith evaluation results object
            experiment_name: Name for the experiment
            include_metadata: Whether to include metadata columns
        
        Returns:
            Path to the exported CSV file
        """
        try:
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{experiment_name}_{timestamp}.csv"
            filepath = self.output_dir / filename
            
            # Extract results data
            results_data = self._extract_results_data(results, include_metadata)
            
            # Write to CSV
            self._write_csv(filepath, results_data)
            
            print(f"✅ Results exported to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            print(f"❌ Error exporting results: {e}")
            return ""
    
    def _extract_results_data(self, results: Any, include_metadata: bool) -> List[Dict[str, Any]]:
        """Extract data from LangSmith results object."""
        results_data = []
        
        try:
            # Handle different LangSmith result structures
            experiment_id = getattr(results, 'experiment_id', 'unknown')
            
            # Try to use to_pandas() method if available (LangSmith ExperimentResults)
            if hasattr(results, 'to_pandas'):
                try:
                    df = results.to_pandas()
                    
                    # Convert DataFrame to list of dictionaries with simplified structure
                    for i, row in df.iterrows():
                        # Extract the key fields we want
                        row_data = {
                            'example_id': i + 1,
                            'original_text': str(row.get('inputs.original_text', '')),
                            'reasoning_text': str(row.get('inputs.reasoning_text', '')),
                            'suggested_text': str(row.get('outputs.suggested_text', '')),
                            'suggested_text_professionalism_score': str(row.get('feedback.wrapper', 'N/A')),
                            'timestamp': datetime.now().isoformat(),
                            'experiment_id': experiment_id,
                        }
                        
                        # Add metadata from evaluation results
                        if 'execution_time' in df.columns:
                            row_data['execution_time_seconds'] = str(row.get('execution_time', ''))
                        
                        # Try to extract token usage and cost from metadata if available
                        # This would need to be stored in the evaluation results
                        row_data['model_used'] = 'gpt-4o-mini'  # Default, could be extracted from metadata
                        row_data['evaluation_method'] = 'langchain_chain'
                        
                        results_data.append(row_data)
                    
                    return results_data
                except Exception as e:
                    print(f"Warning: to_pandas() failed: {e}")
            
            # Try to get results from different possible attributes
            results_list = None
            if hasattr(results, 'results') and results.results:
                results_list = results.results
            elif hasattr(results, 'data') and results.data:
                results_list = results.data
            elif hasattr(results, 'evaluation_results') and results.evaluation_results:
                results_list = results.evaluation_results
            elif hasattr(results, 'runs') and results.runs:
                results_list = results.runs
            elif hasattr(results, 'traces') and results.traces:
                results_list = results.traces
            
            if results_list:
                for i, result in enumerate(results_list):
                    row_data = {
                        'example_id': i + 1,
                        'timestamp': datetime.now().isoformat(),
                        'experiment_id': experiment_id,
                    }
                    
                    # Extract inputs - handle different structures
                    inputs = None
                    if hasattr(result, 'inputs') and result.inputs:
                        inputs = result.inputs
                    elif hasattr(result, 'input') and result.input:
                        inputs = result.input
                    elif isinstance(result, dict) and 'inputs' in result:
                        inputs = result['inputs']
                    
                    if inputs:
                        if isinstance(inputs, dict):
                            row_data.update({
                                'original_text': inputs.get('original_text', ''),
                                'reasoning_text': inputs.get('reasoning_text', ''),
                            })
                        else:
                            row_data['inputs'] = str(inputs)
                    
                    # Extract outputs
                    outputs = None
                    if hasattr(result, 'outputs') and result.outputs:
                        outputs = result.outputs
                    elif hasattr(result, 'output') and result.output:
                        outputs = result.output
                    elif isinstance(result, dict) and 'outputs' in result:
                        outputs = result['outputs']
                    
                    if outputs:
                        if isinstance(outputs, dict):
                            row_data.update({
                                'suggested_text': outputs.get('suggested_text', ''),
                            })
                        else:
                            row_data['outputs'] = str(outputs)
                    
                    # Extract reference outputs
                    reference_outputs = None
                    if hasattr(result, 'reference_outputs') and result.reference_outputs:
                        reference_outputs = result.reference_outputs
                    elif hasattr(result, 'reference') and result.reference:
                        reference_outputs = result.reference
                    elif isinstance(result, dict) and 'reference_outputs' in result:
                        reference_outputs = result['reference_outputs']
                    
                    if reference_outputs:
                        if isinstance(reference_outputs, dict):
                            row_data.update({
                                'reference_suggested_text': reference_outputs.get('suggested_text', ''),
                            })
                        else:
                            row_data['reference_outputs'] = str(reference_outputs)
                    
                    # Extract evaluation scores
                    evaluations = None
                    if hasattr(result, 'evaluations') and result.evaluations:
                        evaluations = result.evaluations
                    elif hasattr(result, 'scores') and result.scores:
                        evaluations = result.scores
                    elif isinstance(result, dict) and 'evaluations' in result:
                        evaluations = result['evaluations']
                    
                    if evaluations:
                        if isinstance(evaluations, dict):
                            for eval_name, eval_result in evaluations.items():
                                if isinstance(eval_result, dict):
                                    row_data[f'{eval_name}_score'] = eval_result.get('score', 0.0)
                                    row_data[f'{eval_name}_reasoning'] = eval_result.get('reasoning', '')
                                else:
                                    row_data[f'{eval_name}_result'] = str(eval_result)
                        else:
                            row_data['evaluations'] = str(evaluations)
                    
                    # Include metadata if requested
                    if include_metadata:
                        metadata = None
                        if hasattr(result, 'metadata') and result.metadata:
                            metadata = result.metadata
                        elif isinstance(result, dict) and 'metadata' in result:
                            metadata = result['metadata']
                        
                        if metadata and isinstance(metadata, dict):
                            for key, value in metadata.items():
                                try:
                                    row_data[f'metadata_{key}'] = str(value)
                                except:
                                    row_data[f'metadata_{key}'] = 'unserializable'
                    
                    results_data.append(row_data)
            
            # If no results found, create a summary row
            if not results_data:
                summary_data = {
                    'example_id': 0,
                    'timestamp': datetime.now().isoformat(),
                    'status': 'completed',
                    'total_examples': 0,
                    'experiment_id': experiment_id,
                }
                
                if include_metadata:
                    try:
                        # Safely extract basic info from results object
                        basic_info = {
                            'type': type(results).__name__,
                            'has_results': hasattr(results, 'results'),
                            'has_experiment_id': hasattr(results, 'experiment_id'),
                        }
                        summary_data['metadata'] = json.dumps(basic_info)
                    except:
                        summary_data['metadata'] = 'unable_to_serialize'
                
                results_data.append(summary_data)
                
        except Exception as e:
            print(f"Warning: Could not extract detailed results: {e}")
            # Create a basic summary
            results_data = [{
                'example_id': 0,
                'timestamp': datetime.now().isoformat(),
                'status': 'completed',
                'experiment_id': getattr(results, 'experiment_id', 'unknown'),
                'error': str(e)
            }]
        
        return results_data
    
    def _write_csv(self, filepath: Path, data: List[Dict[str, Any]]) -> None:
        """Write data to CSV file."""
        if not data:
            print("Warning: No data to write to CSV")
            return
        
        # Get all unique keys from all rows
        all_keys = set()
        for row in data:
            all_keys.update(row.keys())
        
        # Sort keys for consistent column order
        fieldnames = sorted(all_keys)
        
        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
    
    def export_summary_report(self, results: Any, experiment_name: str = "evaluation") -> str:
        """
        Export a summary report of the evaluation.
        
        Args:
            results: LangSmith evaluation results object
            experiment_name: Name for the experiment
        
        Returns:
            Path to the summary report file
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{experiment_name}_summary_{timestamp}.json"
            filepath = self.output_dir / filename
            
            # Get experiment ID from results
            experiment_id = getattr(results, 'experiment_id', 'unknown')
            if hasattr(results, 'experiment_name'):
                experiment_id = results.experiment_name
            
            summary = {
                'experiment_name': experiment_name,
                'timestamp': datetime.now().isoformat(),
                'experiment_id': experiment_id,
                'total_examples': 0,
                'langsmith_url': f"https://smith.langchain.com/experiments/{experiment_id}",
            }
            
            # Add evaluation statistics if available
            if hasattr(results, 'to_pandas'):
                try:
                    df = results.to_pandas()
                    summary['total_examples'] = len(df)
                    
                    # Extract scores from feedback columns
                    score_columns = [col for col in df.columns if 'feedback' in col.lower() or 'score' in col.lower()]
                    if score_columns:
                        scores = []
                        for col in score_columns:
                            for score in df[col].dropna():
                                try:
                                    scores.append(float(score))
                                except:
                                    pass
                        
                        if scores:
                            summary['evaluation_stats'] = {
                                'average_score': sum(scores) / len(scores),
                                'min_score': min(scores),
                                'max_score': max(scores),
                                'total_evaluations': len(scores)
                            }
                except Exception as e:
                    print(f"Warning: Could not extract statistics from pandas: {e}")
            
            elif hasattr(results, 'results') and results.results:
                scores = []
                for result in results.results:
                    if hasattr(result, 'evaluations') and result.evaluations:
                        for eval_name, eval_result in result.evaluations.items():
                            if isinstance(eval_result, dict) and 'score' in eval_result:
                                scores.append(eval_result['score'])
                
                if scores:
                    summary['evaluation_stats'] = {
                        'average_score': sum(scores) / len(scores),
                        'min_score': min(scores),
                        'max_score': max(scores),
                        'total_evaluations': len(scores)
                    }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2)
            
            print(f"✅ Summary report exported to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            print(f"❌ Error exporting summary report: {e}")
            return ""


def export_results_to_csv(
    results: Any, 
    experiment_name: str = "evaluation",
    output_dir: str = "output",
    include_metadata: bool = True
) -> tuple[str, str]:
    """
    Convenience function to export results to CSV and create summary.
    
    Args:
        results: LangSmith evaluation results object
        experiment_name: Name for the experiment
        output_dir: Directory to save files
        include_metadata: Whether to include metadata columns
    
    Returns:
        Tuple of (csv_file_path, summary_file_path)
    """
    exporter = ResultsExporter(output_dir)
    
    csv_path = exporter.export_evaluation_results(
        results, experiment_name, include_metadata
    )
    
    summary_path = exporter.export_summary_report(results, experiment_name)
    
    return csv_path, summary_path
