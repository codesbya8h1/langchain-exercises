"""
Relevancy evaluator for suggestion improvement evaluation using LangChain framework.
"""

from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from ..base import BaseEvaluator, EvaluationResult
from ..prompts.relevancy_prompts import RELEVANCY_EVALUATION_PROMPT
from ..settings import settings


class RelevancyEvaluator(BaseEvaluator):
    """
    Evaluator that assesses how well suggested text improvements address
    the reasoning provided for why original text is unsuitable for professional environments.
    
    Uses LangChain framework for better error handling, consistency, and built-in features.
    """
    
    def __init__(self, model: str = None):
        super().__init__(
            name="relevancy_evaluator",
            description="Evaluates how well suggested text improvements address professional communication concerns using LangChain"
        )
        self.model = model or settings.EVALUATION_MODEL
        self._setup_evaluators()
    
    def _setup_evaluators(self):
        """Set up LangChain-based evaluators with fallback options."""
        try:
            # Initialize LangChain LLM with better error handling
            self.llm = ChatOpenAI(
                model=self.model,
                temperature=0.1,
                max_retries=3,
                request_timeout=30,
                max_tokens=500
            )
            
            # Set up LangChain prompt template
            self.prompt_template = PromptTemplate(
                input_variables=["original_text", "reasoning_text", "suggested_text"],
                template=RELEVANCY_EVALUATION_PROMPT
            )
            
            # Create LangChain chain for evaluation
            self.evaluation_chain = LLMChain(
                llm=self.llm,
                prompt=self.prompt_template,
                verbose=False
            )
            
            print("✅ Using custom LangChain-based relevancy evaluator")
                
        except Exception as e:
            print(f"Warning: Could not set up LangChain evaluators: {e}")
            self.llm = None
            self.evaluation_chain = None
    
    def evaluate(self, inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> EvaluationResult:
        """
        Evaluate the professionalism of suggested text improvements compared to original text.
        
        Args:
            inputs: Contains 'original_text' and 'reasoning_text'
            outputs: Contains 'suggested_text' from the model
            reference_outputs: Contains reference 'suggested_text' (not used in evaluation)
        
        Returns:
            EvaluationResult with professionalism score and reasoning
        """
        try:
            # Use custom LangChain chain for evaluation
            if self.evaluation_chain:
                return self._evaluate_with_langchain_chain(inputs, outputs, reference_outputs)
            
            # Fallback to custom heuristic
            else:
                return self._custom_evaluate(inputs, outputs, reference_outputs)
                
        except Exception as e:
            print(f"Error in LangChain professionalism evaluation: {e}")
            return EvaluationResult(
                score=0.0,
                reasoning=f"Evaluation error: {str(e)}",
                metadata={"error": str(e), "evaluator_type": "error"}
            )
    
    def _evaluate_with_langchain_chain(self, inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> EvaluationResult:
        """Use LangChain chain for custom evaluation."""
        try:
            # Prepare inputs for the chain - compare original vs suggested text
            chain_inputs = {
                "original_text": inputs.get("original_text", ""),
                "reasoning_text": inputs.get("reasoning_text", ""),
                "suggested_text": outputs.get("suggested_text", "")
            }
            
            # Run the evaluation chain
            result = self.evaluation_chain.run(**chain_inputs)
            
            # Parse the result to extract score and reasoning
            score, reasoning = self._parse_evaluation_result(result)
            
            # Get token usage and cost information
            token_usage = self._get_token_usage()
            
            return EvaluationResult(
                score=score,
                reasoning=reasoning,
                metadata={
                    "evaluator_type": "langchain_chain",
                    "model": self.model,
                    "original_text": inputs.get("original_text", ""),
                    "suggested_text": outputs.get("suggested_text", ""),
                    "reasoning_text": inputs.get("reasoning_text", ""),
                    "token_usage": token_usage,
                    "raw_result": result
                }
            )
        except Exception as e:
            print(f"LangChain chain evaluation failed: {e}")
            # Final fallback to custom heuristic
            return self._custom_evaluate(inputs, outputs, reference_outputs)
    
    def _parse_evaluation_result(self, result: str) -> tuple[float, str]:
        """Parse the evaluation result to extract score and reasoning."""
        try:
            import re
            
            # Look for the new format: "Score: [0.0-1.0]"
            score_match = re.search(r'Score:\s*(\d+\.?\d*)', result, re.IGNORECASE)
            if score_match:
                score = float(score_match.group(1))
                # Ensure score is between 0.0 and 1.0
                score = min(max(score, 0.0), 1.0)
            else:
                # Fallback: look for any number in the result
                numbers = re.findall(r'(\d+\.?\d*)', result)
                if numbers:
                    score = float(numbers[0])
                    if score > 1.0:  # Normalize if score is out of 10 or 100
                        score = score / 10.0 if score <= 10 else score / 100.0
                    score = min(max(score, 0.0), 1.0)
                else:
                    score = 0.5  # Default score
            
            # Extract reasoning if available
            reasoning_match = re.search(r'Reasoning:\s*(.+?)(?=Improvements:|$)', result, re.IGNORECASE | re.DOTALL)
            if reasoning_match:
                reasoning = reasoning_match.group(1).strip()
            else:
                reasoning = result
            
            return score, reasoning
            
        except Exception as e:
            print(f"Error parsing evaluation result: {e}")
            return 0.5, result
    
    def _get_token_usage(self) -> Dict[str, Any]:
        """Get token usage and cost information from the LLM."""
        try:
            if hasattr(self.llm, 'get_token_ids') and hasattr(self.llm, 'get_num_tokens'):
                # Try to get token usage from the LLM
                return {
                    "tokens_used": getattr(self.llm, 'token_usage', {}),
                    "model": self.model,
                    "cost_estimate": self._estimate_cost()
                }
            else:
                return {
                    "tokens_used": "unavailable",
                    "model": self.model,
                    "cost_estimate": self._estimate_cost()
                }
        except Exception as e:
            return {
                "tokens_used": f"error: {str(e)}",
                "model": self.model,
                "cost_estimate": "unavailable"
            }
    
    def _estimate_cost(self) -> str:
        """Estimate cost based on model."""
        cost_per_1k_tokens = {
            "gpt-4o-mini": 0.00015,  # $0.15 per 1M input tokens, $0.6 per 1M output tokens
            "gpt-4o": 0.005,  # $5 per 1M input tokens, $15 per 1M output tokens
            "gpt-3.5-turbo": 0.0015,  # $1.5 per 1M input tokens, $2 per 1M output tokens
        }
        
        model_cost = cost_per_1k_tokens.get(self.model, 0.001)
        return f"~${model_cost * 0.001:.6f} per 1k tokens"
    
    def _custom_evaluate(self, inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> EvaluationResult:
        """
        Custom evaluation logic as fallback when LLM-as-judge is not available.
        """
        original_text = inputs.get("original_text", "")
        reasoning_text = inputs.get("reasoning_text", "")
        suggested_text = outputs.get("suggested_text", "")
        reference_text = reference_outputs.get("suggested_text", "")
        
        # Simple heuristic-based evaluation
        score = 0.0
        reasoning_parts = []
        
        # Check if suggested text is professional (no slang indicators)
        slang_indicators = ["yo", "bruh", "lit", "fr", "no cap", "bussin", "sus", "periodt"]
        has_slang = any(indicator in suggested_text.lower() for indicator in slang_indicators)
        
        if not has_slang:
            score += 0.4
            reasoning_parts.append("Suggested text appears professional (no slang detected)")
        else:
            reasoning_parts.append("Suggested text still contains informal language")
        
        # Check if suggested text is different from original
        if suggested_text.lower() != original_text.lower():
            score += 0.3
            reasoning_parts.append("Suggested text differs from original")
        else:
            reasoning_parts.append("Suggested text is identical to original")
        
        # Check if suggested text is similar to reference (if available)
        if reference_text and suggested_text.lower() != reference_text.lower():
            # Simple similarity check
            common_words = set(suggested_text.lower().split()) & set(reference_text.lower().split())
            if len(common_words) > 0:
                score += 0.2
                reasoning_parts.append("Suggested text shares some professional language with reference")
            else:
                reasoning_parts.append("Suggested text differs significantly from reference")
        
        # Check length appropriateness
        if 10 <= len(suggested_text) <= 200:
            score += 0.1
            reasoning_parts.append("Suggested text has appropriate length")
        else:
            reasoning_parts.append("Suggested text length may be inappropriate")
        
        reasoning = "; ".join(reasoning_parts)
        
        return EvaluationResult(
            score=min(score, 1.0),
            reasoning=reasoning,
            metadata={
                "evaluator_type": "custom_heuristic",
                "model": self.model,
                "original_text": original_text,
                "suggested_text": suggested_text,
                "reasoning_text": reasoning_text,
                "token_usage": self._get_token_usage()
            }
        )


def create_relevancy_evaluator(model: str = None) -> RelevancyEvaluator:
    """
    Factory function to create a LangChain-based relevancy evaluator.
    
    Args:
        model: LLM model to use for evaluation
    
    Returns:
        RelevancyEvaluator instance with LangChain framework
    """
    return RelevancyEvaluator(model=model)
