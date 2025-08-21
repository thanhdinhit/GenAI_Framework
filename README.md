# GenAI Framework

A comprehensive Python framework for working with Large Language Models (LLMs) and prompt engineering.

## Features

- **Multi-Provider LLM Support**: OpenAI GPT and Anthropic Claude
- **Advanced Prompt Engineering**: Templates, few-shot learning, chaining
- **Production-Ready Utilities**: Rate limiting, caching, error handling
- **Comprehensive Testing**: Unit tests and integration tests
- **Interactive Examples**: Jupyter notebooks and Python scripts

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Usage

```python
from src.llm import GPTClient
from src.prompt_engineering import PromptTemplate

# Initialize client
client = GPTClient(api_key="your-openai-key")

# Create and use a template
template = PromptTemplate(
    name="summarizer",
    user="Summarize this text: {text}"
)

formatted = template.format(text="Your text here...")
response = client.complete(formatted["user"])
print(response.content)
```

## Project Structure

```
GenAI/
├── src/                          # Core framework code
│   ├── llm/                     # LLM client implementations
│   ├── prompt_engineering/      # Prompt engineering tools
│   ├── utils/                   # Utility modules
│   └── handlers/                # Error and event handlers
├── config/                       # Configuration files
├── tests/                        # Test suites
├── examples/                     # Example scripts
├── notebooks/                    # Jupyter notebooks
└── docs/                        # Documentation
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [API Reference](docs/api_reference.md)
- [Usage Guide](docs/usage.md)

## Examples

### Basic Completion
```bash
python examples/basic_completion.py
```

### Interactive Chat
```bash
python examples/chat_session.py
```

### Prompt Chaining
```bash
python examples/chain_prompts.py
```

### Jupyter Notebooks
```bash
jupyter notebook notebooks/prompt_testing.ipynb
```

## Configuration

Set your API keys as environment variables:

```bash
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Run the test suite
5. Submit a pull request

## Testing

Run the test suite:

```bash
python -m pytest tests/
```

## License

MIT License - see LICENSE file for details.

## Support

For questions and support, please refer to the documentation or open an issue on GitHub.
# GenAI_Framework
