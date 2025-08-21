"""
Few-shot learning implementation for prompt engineering.
"""
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Example:
    """Represents a single example for few-shot learning."""
    input: str
    output: str
    metadata: Optional[Dict[str, Any]] = None
    
    def to_text(self, input_label: str = "Input", output_label: str = "Output") -> str:
        """
        Convert example to text format.
        
        Args:
            input_label: Label for input section
            output_label: Label for output section
            
        Returns:
            Formatted example text
        """
        return f"{input_label}: {self.input}\n{output_label}: {self.output}"


class FewShotLearning:
    """Few-shot learning implementation for prompt engineering."""
    
    def __init__(self, examples: Optional[List[Example]] = None):
        """
        Initialize few-shot learning with examples.
        
        Args:
            examples: List of examples for few-shot learning
        """
        self.examples = examples or []
    
    def add_example(self, input_text: str, output_text: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Add a new example.
        
        Args:
            input_text: Input text for the example
            output_text: Expected output text
            metadata: Optional metadata for the example
        """
        example = Example(input=input_text, output=output_text, metadata=metadata)
        self.examples.append(example)
        logger.info(f"Added example: {input_text[:50]}...")
    
    def remove_example(self, index: int) -> bool:
        """
        Remove an example by index.
        
        Args:
            index: Index of example to remove
            
        Returns:
            True if removed, False if index out of range
        """
        if 0 <= index < len(self.examples):
            removed = self.examples.pop(index)
            logger.info(f"Removed example at index {index}")
            return True
        return False
    
    def get_examples_text(self, 
                         max_examples: Optional[int] = None,
                         input_label: str = "Input",
                         output_label: str = "Output",
                         separator: str = "\n\n") -> str:
        """
        Get formatted text representation of examples.
        
        Args:
            max_examples: Maximum number of examples to include
            input_label: Label for input sections
            output_label: Label for output sections
            separator: Separator between examples
            
        Returns:
            Formatted examples text
        """
        examples_to_use = self.examples
        if max_examples is not None:
            examples_to_use = self.examples[:max_examples]
        
        formatted_examples = [
            example.to_text(input_label, output_label)
            for example in examples_to_use
        ]
        
        return separator.join(formatted_examples)
    
    def create_few_shot_prompt(self, 
                              task_description: str,
                              new_input: str,
                              max_examples: Optional[int] = None,
                              input_label: str = "Input",
                              output_label: str = "Output") -> str:
        """
        Create a few-shot prompt with examples and new input.
        
        Args:
            task_description: Description of the task
            new_input: New input to process
            max_examples: Maximum number of examples to include
            input_label: Label for input sections
            output_label: Label for output sections
            
        Returns:
            Complete few-shot prompt
        """
        if not self.examples:
            logger.warning("No examples available for few-shot prompt")
            return f"{task_description}\n\n{input_label}: {new_input}\n{output_label}:"
        
        examples_text = self.get_examples_text(max_examples, input_label, output_label)
        
        prompt_parts = [
            task_description,
            "Here are some examples:",
            examples_text,
            f"{input_label}: {new_input}",
            f"{output_label}:"
        ]
        
        return "\n\n".join(prompt_parts)
    
    def select_best_examples(self, 
                           new_input: str, 
                           max_examples: int = 3,
                           similarity_function: Optional[callable] = None) -> List[Example]:
        """
        Select the best examples for the given input.
        
        Args:
            new_input: New input to find similar examples for
            max_examples: Maximum number of examples to return
            similarity_function: Function to calculate similarity (input, example) -> float
            
        Returns:
            List of best matching examples
        """
        if not self.examples:
            return []
        
        if similarity_function is None:
            # Default similarity: simple word overlap
            similarity_function = self._default_similarity
        
        # Calculate similarities
        similarities = []
        for example in self.examples:
            similarity = similarity_function(new_input, example.input)
            similarities.append((similarity, example))
        
        # Sort by similarity (descending) and take top examples
        similarities.sort(key=lambda x: x[0], reverse=True)
        return [example for _, example in similarities[:max_examples]]
    
    def _default_similarity(self, text1: str, text2: str) -> float:
        """
        Default similarity function based on word overlap.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score between 0 and 1
        """
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def create_adaptive_prompt(self, 
                             task_description: str,
                             new_input: str,
                             max_examples: int = 3,
                             similarity_function: Optional[callable] = None) -> str:
        """
        Create an adaptive few-shot prompt that selects best examples.
        
        Args:
            task_description: Description of the task
            new_input: New input to process
            max_examples: Maximum number of examples to include
            similarity_function: Function to calculate similarity
            
        Returns:
            Adaptive few-shot prompt
        """
        best_examples = self.select_best_examples(
            new_input, max_examples, similarity_function
        )
        
        if not best_examples:
            return f"{task_description}\n\nInput: {new_input}\nOutput:"
        
        examples_text = "\n\n".join([
            example.to_text() for example in best_examples
        ])
        
        prompt_parts = [
            task_description,
            "Here are some relevant examples:",
            examples_text,
            f"Input: {new_input}",
            "Output:"
        ]
        
        return "\n\n".join(prompt_parts)
    
    def evaluate_examples(self, test_cases: List[Dict[str, str]]) -> Dict[str, float]:
        """
        Evaluate the quality of examples using test cases.
        
        Args:
            test_cases: List of test cases with 'input' and 'expected_output'
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not test_cases:
            return {'accuracy': 0.0, 'coverage': 0.0}
        
        total_cases = len(test_cases)
        covered_cases = 0
        
        for test_case in test_cases:
            test_input = test_case['input']
            # Check if we have similar examples
            best_examples = self.select_best_examples(test_input, max_examples=1)
            if best_examples and self._default_similarity(test_input, best_examples[0].input) > 0.3:
                covered_cases += 1
        
        coverage = covered_cases / total_cases if total_cases > 0 else 0.0
        
        return {
            'coverage': coverage,
            'total_examples': len(self.examples),
            'test_cases': total_cases,
            'covered_cases': covered_cases
        }
    
    def export_examples(self) -> List[Dict[str, Any]]:
        """
        Export examples to a list of dictionaries.
        
        Returns:
            List of example dictionaries
        """
        return [
            {
                'input': example.input,
                'output': example.output,
                'metadata': example.metadata
            }
            for example in self.examples
        ]
    
    def import_examples(self, examples_data: List[Dict[str, Any]]):
        """
        Import examples from a list of dictionaries.
        
        Args:
            examples_data: List of example dictionaries
        """
        self.examples = []
        for data in examples_data:
            example = Example(
                input=data['input'],
                output=data['output'],
                metadata=data.get('metadata')
            )
            self.examples.append(example)
        
        logger.info(f"Imported {len(self.examples)} examples")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the examples.
        
        Returns:
            Dictionary with statistics
        """
        if not self.examples:
            return {
                'total_examples': 0,
                'avg_input_length': 0,
                'avg_output_length': 0
            }
        
        input_lengths = [len(ex.input) for ex in self.examples]
        output_lengths = [len(ex.output) for ex in self.examples]
        
        return {
            'total_examples': len(self.examples),
            'avg_input_length': sum(input_lengths) / len(input_lengths),
            'avg_output_length': sum(output_lengths) / len(output_lengths),
            'min_input_length': min(input_lengths),
            'max_input_length': max(input_lengths),
            'min_output_length': min(output_lengths),
            'max_output_length': max(output_lengths)
        }
