"""
Tests for prompt engineering modules.
"""
import pytest
from src.prompt_engineering.templates import PromptTemplate, PromptManager
from src.prompt_engineering.few_shot import FewShotLearning, Example
from src.prompt_engineering.chainer import PromptChain, ChainStep


class TestPromptTemplate:
    """Test prompt template functionality."""
    
    def test_template_creation(self):
        """Test creating a prompt template."""
        template = PromptTemplate(
            name="test_template",
            system="You are a helpful assistant.",
            user="Please help with: {task}"
        )
        
        assert template.name == "test_template"
        assert template.system == "You are a helpful assistant."
        assert "task" in template.user
    
    def test_template_formatting(self):
        """Test template formatting with variables."""
        template = PromptTemplate(
            name="test_template",
            system="You are a {role}.",
            user="Please help with: {task}"
        )
        
        result = template.format(role="assistant", task="coding")
        
        assert result["system"] == "You are a assistant."
        assert result["user"] == "Please help with: coding"
    
    def test_missing_variable_error(self):
        """Test error when variable is missing."""
        template = PromptTemplate(
            name="test_template",
            user="Hello {name}"
        )
        
        with pytest.raises(KeyError):
            template.format()
    
    def test_get_variables(self):
        """Test extracting variables from template."""
        template = PromptTemplate(
            name="test_template",
            system="You are a ${role}.",
            user="Help with ${task} for ${user_name}"
        )
        
        variables = template.get_variables()
        expected_vars = {"role", "task", "user_name"}
        assert set(variables).issubset(expected_vars)
    
    def test_validate_variables(self):
        """Test variable validation."""
        template = PromptTemplate(
            name="test_template",
            user="Hello ${name}"
        )
        
        assert template.validate_variables(name="John") is True
        assert template.validate_variables() is False


class TestPromptManager:
    """Test prompt manager functionality."""
    
    def test_add_template(self):
        """Test adding a template."""
        manager = PromptManager()
        template = PromptTemplate(name="test", user="Hello")
        
        manager.add_template(template)
        
        assert "test" in manager.list_templates()
        assert manager.get_template("test") == template
    
    def test_remove_template(self):
        """Test removing a template."""
        manager = PromptManager()
        template = PromptTemplate(name="test", user="Hello")
        
        manager.add_template(template)
        assert manager.remove_template("test") is True
        assert manager.get_template("test") is None
        assert manager.remove_template("nonexistent") is False
    
    def test_search_templates(self):
        """Test searching templates."""
        manager = PromptManager()
        
        manager.add_template(PromptTemplate(name="code_review", user="Review this code"))
        manager.add_template(PromptTemplate(name="write_code", user="Write some code"))
        manager.add_template(PromptTemplate(name="summarize", user="Summarize this text"))
        
        results = manager.search_templates("code")
        assert "code_review" in results
        assert "write_code" in results
        assert "summarize" not in results


class TestFewShotLearning:
    """Test few-shot learning functionality."""
    
    def test_example_creation(self):
        """Test creating examples."""
        example = Example(input="2+2", output="4")
        
        assert example.input == "2+2"
        assert example.output == "4"
        assert example.metadata is None
    
    def test_add_example(self):
        """Test adding examples to few-shot learning."""
        fsl = FewShotLearning()
        
        fsl.add_example("What is 2+2?", "4")
        fsl.add_example("What is 3+3?", "6")
        
        assert len(fsl.examples) == 2
        assert fsl.examples[0].input == "What is 2+2?"
        assert fsl.examples[0].output == "4"
    
    def test_remove_example(self):
        """Test removing examples."""
        fsl = FewShotLearning()
        fsl.add_example("Test input", "Test output")
        
        assert fsl.remove_example(0) is True
        assert len(fsl.examples) == 0
        assert fsl.remove_example(0) is False
    
    def test_get_examples_text(self):
        """Test formatting examples as text."""
        fsl = FewShotLearning()
        fsl.add_example("2+2", "4")
        fsl.add_example("3+3", "6")
        
        text = fsl.get_examples_text(max_examples=1)
        
        assert "Input: 2+2" in text
        assert "Output: 4" in text
        assert "3+3" not in text  # Should be limited to 1 example
    
    def test_create_few_shot_prompt(self):
        """Test creating few-shot prompts."""
        fsl = FewShotLearning()
        fsl.add_example("2+2", "4")
        fsl.add_example("3+3", "6")
        
        prompt = fsl.create_few_shot_prompt(
            task_description="Solve math problems",
            new_input="4+4"
        )
        
        assert "Solve math problems" in prompt
        assert "Here are some examples:" in prompt
        assert "2+2" in prompt
        assert "4+4" in prompt
        assert prompt.endswith("Output:")
    
    def test_empty_examples_prompt(self):
        """Test prompt creation with no examples."""
        fsl = FewShotLearning()
        
        prompt = fsl.create_few_shot_prompt(
            task_description="Solve math problems",
            new_input="4+4"
        )
        
        assert "Solve math problems" in prompt
        assert "4+4" in prompt
        assert "Here are some examples:" not in prompt
    
    def test_similarity_function(self):
        """Test default similarity function."""
        fsl = FewShotLearning()
        
        similarity = fsl._default_similarity("hello world", "hello there")
        assert 0 < similarity < 1  # Should have some similarity
        
        similarity = fsl._default_similarity("hello", "hello")
        assert similarity == 1.0  # Identical should be 1.0
        
        similarity = fsl._default_similarity("hello", "goodbye")
        assert similarity == 0.0  # No overlap should be 0.0
    
    def test_select_best_examples(self):
        """Test selecting best examples."""
        fsl = FewShotLearning()
        fsl.add_example("add two numbers", "addition")
        fsl.add_example("subtract numbers", "subtraction")
        fsl.add_example("multiply values", "multiplication")
        
        best = fsl.select_best_examples("add three numbers", max_examples=2)
        
        assert len(best) <= 2
        # Should prefer the addition example due to word overlap
        assert best[0].input == "add two numbers"
    
    def test_adaptive_prompt(self):
        """Test adaptive prompt creation."""
        fsl = FewShotLearning()
        fsl.add_example("calculate sum", "addition")
        fsl.add_example("find difference", "subtraction")
        
        prompt = fsl.create_adaptive_prompt(
            task_description="Identify operation type",
            new_input="compute total",
            max_examples=1
        )
        
        assert "Identify operation type" in prompt
        assert "compute total" in prompt
        # Should select the most similar example
        assert "calculate sum" in prompt
    
    def test_export_import_examples(self):
        """Test exporting and importing examples."""
        fsl = FewShotLearning()
        fsl.add_example("input1", "output1", {"source": "test"})
        fsl.add_example("input2", "output2")
        
        exported = fsl.export_examples()
        assert len(exported) == 2
        assert exported[0]["input"] == "input1"
        assert exported[0]["metadata"]["source"] == "test"
        
        new_fsl = FewShotLearning()
        new_fsl.import_examples(exported)
        
        assert len(new_fsl.examples) == 2
        assert new_fsl.examples[0].input == "input1"
        assert new_fsl.examples[0].metadata["source"] == "test"
    
    def test_get_statistics(self):
        """Test getting statistics."""
        fsl = FewShotLearning()
        fsl.add_example("short", "ok")
        fsl.add_example("this is a longer input", "longer output response")
        
        stats = fsl.get_statistics()
        
        assert stats["total_examples"] == 2
        assert stats["avg_input_length"] > 0
        assert stats["avg_output_length"] > 0
        assert stats["min_input_length"] == len("short")
        assert stats["max_input_length"] == len("this is a longer input")


class TestPromptChain:
    """Test prompt chain functionality."""
    
    def test_chain_creation(self):
        """Test creating a prompt chain."""
        chain = PromptChain(name="test_chain", description="Test chain")
        
        assert chain.name == "test_chain"
        assert chain.description == "Test chain"
        assert len(chain.steps) == 0
    
    def test_add_step(self):
        """Test adding steps to chain."""
        chain = PromptChain()
        
        chain.add_step(
            name="step1",
            prompt_template="Process: {input}",
            required_inputs=["input"],
            output_key="step1_result"
        )
        
        assert len(chain.steps) == 1
        assert chain.steps[0].name == "step1"
        assert chain.steps[0].output_key == "step1_result"
    
    def test_set_context(self):
        """Test setting initial context."""
        chain = PromptChain()
        
        chain.set_context(input="test input", user="john")
        
        assert chain.context["input"] == "test input"
        assert chain.context["user"] == "john"
    
    def test_method_chaining(self):
        """Test method chaining."""
        chain = (PromptChain(name="test")
                .add_step("step1", "Template: {input}")
                .set_context(input="test"))
        
        assert chain.name == "test"
        assert len(chain.steps) == 1
        assert chain.context["input"] == "test"
    
    def test_to_dict(self):
        """Test converting chain to dictionary."""
        chain = PromptChain(name="test", description="Test chain")
        chain.add_step("step1", "Template: {input}", required_inputs=["input"])
        
        data = chain.to_dict()
        
        assert data["name"] == "test"
        assert data["description"] == "Test chain"
        assert len(data["steps"]) == 1
        assert data["steps"][0]["name"] == "step1"
    
    def test_from_dict(self):
        """Test creating chain from dictionary."""
        data = {
            "name": "test_chain",
            "description": "Test description",
            "steps": [
                {
                    "name": "step1",
                    "prompt_template": "Process: {input}",
                    "required_inputs": ["input"],
                    "output_key": "result"
                }
            ]
        }
        
        chain = PromptChain.from_dict(data)
        
        assert chain.name == "test_chain"
        assert chain.description == "Test description"
        assert len(chain.steps) == 1
        assert chain.steps[0].name == "step1"


class TestPromptEngineeringIntegration:
    """Integration tests for prompt engineering modules."""
    
    def test_template_with_few_shot(self):
        """Test combining templates with few-shot learning."""
        # Create few-shot examples
        fsl = FewShotLearning()
        fsl.add_example("Hello", "Hi there!")
        fsl.add_example("Goodbye", "See you later!")
        
        # Create template that uses few-shot
        template = PromptTemplate(
            name="chat_template",
            system="You are a friendly chatbot.",
            user="{examples}\n\nUser: {user_input}\nBot:"
        )
        
        # Format template with few-shot examples
        examples_text = fsl.get_examples_text()
        formatted = template.format(examples=examples_text, user_input="How are you?")
        
        assert "You are a friendly chatbot." in formatted["system"]
        assert "Hello" in formatted["user"]
        assert "How are you?" in formatted["user"]
    
    def test_chain_with_few_shot(self):
        """Test using few-shot learning in prompt chains."""
        fsl = FewShotLearning()
        fsl.add_example("analyze sentiment: I love this!", "positive")
        fsl.add_example("analyze sentiment: This is terrible.", "negative")
        
        chain = PromptChain(name="sentiment_analysis")
        chain.add_step(
            name="classify",
            prompt_template="{examples}\n\nanalyze sentiment: {text}",
            required_inputs=["examples", "text"]
        )
        
        # Set context with few-shot examples
        examples_text = fsl.get_examples_text()
        chain.set_context(examples=examples_text, text="This is amazing!")
        
        # Check that the step can access the examples
        step = chain.steps[0]
        formatted = step.prompt_template.format(**chain.context)
        
        assert "I love this!" in formatted
        assert "This is amazing!" in formatted
