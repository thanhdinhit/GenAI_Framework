"""
Prompt chaining implementation for complex multi-step tasks.
"""
from typing import List, Dict, Any, Optional, Callable, Union
import logging
from dataclasses import dataclass
from enum import Enum
import asyncio

logger = logging.getLogger(__name__)


class ChainStepStatus(Enum):
    """Status of a chain step."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class ChainStep:
    """Represents a single step in a prompt chain."""
    name: str
    prompt_template: str
    description: Optional[str] = None
    required_inputs: Optional[List[str]] = None
    output_key: Optional[str] = None
    condition: Optional[Callable[[Dict[str, Any]], bool]] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.required_inputs is None:
            self.required_inputs = []
        if self.output_key is None:
            self.output_key = f"{self.name}_output"


@dataclass
class ChainResult:
    """Result of executing a chain step."""
    step_name: str
    status: ChainStepStatus
    output: Optional[str] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    execution_time: Optional[float] = None


class ChainedPrompt:
    """A single chained prompt that can reference previous outputs."""
    
    def __init__(self, 
                 template: str, 
                 name: str = "",
                 required_variables: Optional[List[str]] = None):
        """
        Initialize a chained prompt.
        
        Args:
            template: Prompt template with variable placeholders
            name: Name of this prompt
            required_variables: List of required variable names
        """
        self.template = template
        self.name = name or f"prompt_{id(self)}"
        self.required_variables = required_variables or []
    
    def format(self, context: Dict[str, Any]) -> str:
        """
        Format the prompt with context variables.
        
        Args:
            context: Dictionary of variables to substitute
            
        Returns:
            Formatted prompt
        """
        try:
            return self.template.format(**context)
        except KeyError as e:
            missing_var = str(e).strip("'")
            logger.error(f"Missing variable '{missing_var}' for prompt '{self.name}'")
            raise
    
    def validate_context(self, context: Dict[str, Any]) -> bool:
        """
        Validate that all required variables are present in context.
        
        Args:
            context: Context to validate
            
        Returns:
            True if valid, False otherwise
        """
        missing_vars = set(self.required_variables) - set(context.keys())
        if missing_vars:
            logger.warning(f"Missing variables for '{self.name}': {missing_vars}")
            return False
        return True


class PromptChain:
    """A chain of prompts that can be executed sequentially or conditionally."""
    
    def __init__(self, name: str = "", description: str = ""):
        """
        Initialize a prompt chain.
        
        Args:
            name: Name of the chain
            description: Description of what the chain does
        """
        self.name = name
        self.description = description
        self.steps: List[ChainStep] = []
        self.context: Dict[str, Any] = {}
        self.results: List[ChainResult] = []
    
    def add_step(self, 
                 name: str,
                 prompt_template: str,
                 description: Optional[str] = None,
                 required_inputs: Optional[List[str]] = None,
                 output_key: Optional[str] = None,
                 condition: Optional[Callable[[Dict[str, Any]], bool]] = None,
                 metadata: Optional[Dict[str, Any]] = None) -> 'PromptChain':
        """
        Add a step to the chain.
        
        Args:
            name: Step name
            prompt_template: Prompt template for this step
            description: Step description
            required_inputs: List of required input variables
            output_key: Key to store the output in context
            condition: Optional condition function to determine if step should run
            metadata: Optional metadata for the step
            
        Returns:
            Self for method chaining
        """
        step = ChainStep(
            name=name,
            prompt_template=prompt_template,
            description=description,
            required_inputs=required_inputs,
            output_key=output_key,
            condition=condition,
            metadata=metadata
        )
        self.steps.append(step)
        logger.info(f"Added step '{name}' to chain '{self.name}'")
        return self
    
    def set_context(self, **kwargs) -> 'PromptChain':
        """
        Set initial context variables.
        
        Args:
            **kwargs: Context variables
            
        Returns:
            Self for method chaining
        """
        self.context.update(kwargs)
        return self
    
    def execute_step(self, 
                    step: ChainStep, 
                    llm_client,
                    context: Dict[str, Any]) -> ChainResult:
        """
        Execute a single step in the chain.
        
        Args:
            step: Step to execute
            llm_client: LLM client to use
            context: Current context
            
        Returns:
            Result of step execution
        """
        import time
        start_time = time.time()
        
        try:
            # Check condition if present
            if step.condition and not step.condition(context):
                logger.info(f"Skipping step '{step.name}' due to condition")
                return ChainResult(
                    step_name=step.name,
                    status=ChainStepStatus.SKIPPED,
                    execution_time=time.time() - start_time
                )
            
            # Validate required inputs
            missing_inputs = set(step.required_inputs) - set(context.keys())
            if missing_inputs:
                error_msg = f"Missing required inputs: {missing_inputs}"
                logger.error(f"Step '{step.name}' failed: {error_msg}")
                return ChainResult(
                    step_name=step.name,
                    status=ChainStepStatus.FAILED,
                    error=error_msg,
                    execution_time=time.time() - start_time
                )
            
            # Format prompt
            formatted_prompt = step.prompt_template.format(**context)
            logger.info(f"Executing step '{step.name}'")
            
            # Execute with LLM
            response = llm_client.complete(formatted_prompt)
            output = response.content
            
            # Store output in context
            context[step.output_key] = output
            
            return ChainResult(
                step_name=step.name,
                status=ChainStepStatus.COMPLETED,
                output=output,
                metadata={'usage': response.usage},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            error_msg = f"Error executing step '{step.name}': {str(e)}"
            logger.error(error_msg)
            return ChainResult(
                step_name=step.name,
                status=ChainStepStatus.FAILED,
                error=error_msg,
                execution_time=time.time() - start_time
            )
    
    async def aexecute_step(self, 
                           step: ChainStep, 
                           llm_client,
                           context: Dict[str, Any]) -> ChainResult:
        """
        Asynchronously execute a single step in the chain.
        """
        import time
        start_time = time.time()
        
        try:
            # Check condition if present
            if step.condition and not step.condition(context):
                logger.info(f"Skipping step '{step.name}' due to condition")
                return ChainResult(
                    step_name=step.name,
                    status=ChainStepStatus.SKIPPED,
                    execution_time=time.time() - start_time
                )
            
            # Validate required inputs
            missing_inputs = set(step.required_inputs) - set(context.keys())
            if missing_inputs:
                error_msg = f"Missing required inputs: {missing_inputs}"
                logger.error(f"Step '{step.name}' failed: {error_msg}")
                return ChainResult(
                    step_name=step.name,
                    status=ChainStepStatus.FAILED,
                    error=error_msg,
                    execution_time=time.time() - start_time
                )
            
            # Format prompt
            formatted_prompt = step.prompt_template.format(**context)
            logger.info(f"Executing step '{step.name}' asynchronously")
            
            # Execute with LLM
            response = await llm_client.acomplete(formatted_prompt)
            output = response.content
            
            # Store output in context
            context[step.output_key] = output
            
            return ChainResult(
                step_name=step.name,
                status=ChainStepStatus.COMPLETED,
                output=output,
                metadata={'usage': response.usage},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            error_msg = f"Error executing step '{step.name}': {str(e)}"
            logger.error(error_msg)
            return ChainResult(
                step_name=step.name,
                status=ChainStepStatus.FAILED,
                error=error_msg,
                execution_time=time.time() - start_time
            )
    
    def execute(self, llm_client, initial_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute the entire chain.
        
        Args:
            llm_client: LLM client to use for execution
            initial_context: Initial context variables
            
        Returns:
            Final context with all results
        """
        # Initialize context
        context = self.context.copy()
        if initial_context:
            context.update(initial_context)
        
        self.results = []
        
        logger.info(f"Starting execution of chain '{self.name}' with {len(self.steps)} steps")
        
        for step in self.steps:
            result = self.execute_step(step, llm_client, context)
            self.results.append(result)
            
            # Stop execution if step failed and no error handling
            if result.status == ChainStepStatus.FAILED:
                logger.error(f"Chain execution stopped due to failed step: {step.name}")
                break
        
        logger.info(f"Chain '{self.name}' execution completed")
        return context
    
    async def aexecute(self, llm_client, initial_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Asynchronously execute the entire chain.
        """
        # Initialize context
        context = self.context.copy()
        if initial_context:
            context.update(initial_context)
        
        self.results = []
        
        logger.info(f"Starting async execution of chain '{self.name}' with {len(self.steps)} steps")
        
        for step in self.steps:
            result = await self.aexecute_step(step, llm_client, context)
            self.results.append(result)
            
            # Stop execution if step failed
            if result.status == ChainStepStatus.FAILED:
                logger.error(f"Chain execution stopped due to failed step: {step.name}")
                break
        
        logger.info(f"Chain '{self.name}' async execution completed")
        return context
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """
        Get summary of the last execution.
        
        Returns:
            Dictionary with execution summary
        """
        if not self.results:
            return {'status': 'not_executed'}
        
        total_time = sum(r.execution_time or 0 for r in self.results)
        status_counts = {}
        for result in self.results:
            status = result.status.value
            status_counts[status] = status_counts.get(status, 0) + 1
        
        return {
            'total_steps': len(self.results),
            'total_execution_time': total_time,
            'status_counts': status_counts,
            'success_rate': status_counts.get('completed', 0) / len(self.results) if self.results else 0,
            'results': [
                {
                    'step': r.step_name,
                    'status': r.status.value,
                    'execution_time': r.execution_time,
                    'has_output': bool(r.output),
                    'error': r.error
                }
                for r in self.results
            ]
        }
    
    def reset(self):
        """Reset the chain context and results."""
        self.context = {}
        self.results = []
        logger.info(f"Reset chain '{self.name}'")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert chain to dictionary representation."""
        return {
            'name': self.name,
            'description': self.description,
            'steps': [
                {
                    'name': step.name,
                    'prompt_template': step.prompt_template,
                    'description': step.description,
                    'required_inputs': step.required_inputs,
                    'output_key': step.output_key,
                    'metadata': step.metadata
                }
                for step in self.steps
            ]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptChain':
        """Create chain from dictionary representation."""
        chain = cls(name=data.get('name', ''), description=data.get('description', ''))
        
        for step_data in data.get('steps', []):
            chain.add_step(
                name=step_data['name'],
                prompt_template=step_data['prompt_template'],
                description=step_data.get('description'),
                required_inputs=step_data.get('required_inputs'),
                output_key=step_data.get('output_key'),
                metadata=step_data.get('metadata')
            )
        
        return chain
