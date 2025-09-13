"""
Prompts for relevancy evaluation.
"""

RELEVANCY_EVALUATION_PROMPT = """
You are an expert evaluator assessing the professionalism of text improvements.

Task: Compare the original text with the suggested text and evaluate how much more professional the suggested text is.

Original Text: {original_text}
Reasoning for Improvement: {reasoning_text}
Suggested Text: {suggested_text}

Evaluation Criteria:
1. Professional Language: Does the suggested text use appropriate professional vocabulary and tone?
2. Formality Level: Is the suggested text appropriately formal for business communication?
3. Clarity: Is the suggested text clear and unambiguous?
4. Grammar & Structure: Is the suggested text grammatically correct and well-structured?
5. Issue Resolution: Does the suggested text address the specific problems mentioned in the reasoning?

Scoring Guidelines:
- 0.0-0.2: Poor - Little to no improvement in professionalism
- 0.3-0.5: Fair - Some improvement but still has issues
- 0.6-0.7: Good - Clear improvement with minor issues
- 0.8-0.9: Very Good - Significant improvement, highly professional
- 1.0: Excellent - Perfect professional transformation

Please provide:
1. A professionalism score from 0.0 to 1.0
2. Brief reasoning for your score
3. Key improvements made (or issues remaining)

Format your response as:
Score: [0.0-1.0]
Reasoning: [brief explanation]
Improvements: [key changes made]
"""

PROFESSIONAL_IMPROVEMENT_PROMPT = """
You are an expert in professional communication. Your task is to improve informal or slang text to make it suitable for professional environments.

Original Text: {original_text}
Reasoning for Improvement: {reasoning_text}

Please provide a professional version of the text that:
1. Addresses all the issues mentioned in the reasoning
2. Maintains the core message and intent
3. Uses appropriate professional language
4. Is clear, concise, and grammatically correct
5. Follows standard business communication conventions

Suggested Professional Text:
"""

CORRECTNESS_EVALUATION_PROMPT = """
You are an expert evaluator assessing the correctness of text improvements for professional communication.

Original Text: {original_text}
Reasoning: {reasoning_text}
Suggested Text: {suggested_text}

Evaluate the suggested text on:
1. Grammar and syntax correctness
2. Professional tone and language
3. Clarity and conciseness
4. Appropriateness for business communication
5. How well it addresses the reasoning provided

Provide a correctness score from 0.0 to 1.0 and detailed reasoning.
"""
