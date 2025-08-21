#!/usr/bin/env python3
"""
GenAI Framework - Main Entry Point

This module provides the main entry point for the GenAI Framework.
It can be used to run examples, tests, and framework utilities.
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path


def setup_environment():
    """Set up the development environment."""
    print("🚀 Setting up GenAI Framework...")
    
    # Check Python version
    if sys.version_info < (3, 9):
        print(f"❌ Python 3.9+ required. Current: {sys.version_info.major}.{sys.version_info.minor}")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Create virtual environment if it doesn't exist
    venv_path = Path("venv")
    if not venv_path.exists():
        print("📦 Creating virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
    else:
        print("✅ Virtual environment exists")
    
    # Install dependencies
    if os.name == 'nt':  # Windows
        pip_cmd = "venv\\Scripts\\pip"
        python_cmd = "venv\\Scripts\\python"
    else:  # Unix/Linux/macOS
        pip_cmd = "venv/bin/pip"
        python_cmd = "venv/bin/python"
    
    print("📚 Installing dependencies...")
    subprocess.run([pip_cmd, "install", "--upgrade", "pip"], check=True)
    subprocess.run([pip_cmd, "install", "-r", "requirements.txt"], check=True)
    
    # Create necessary directories
    for directory in ["logs", "cache", "temp"]:
        Path(directory).mkdir(exist_ok=True)
    
    # Copy environment template if needed
    if not Path(".env").exists() and Path("env.example").exists():
        print("📋 Creating .env from template...")
        import shutil
        shutil.copy("env.example", ".env")
        print("⚠️ Please edit .env with your API keys")
    
    print("✅ Setup completed successfully!")
    return True


def run_tests(test_type="all"):
    """Run the test suite."""
    print("🧪 Running tests...")
    
    if os.name == 'nt':
        python_cmd = "venv\\Scripts\\python"
    else:
        python_cmd = "venv/bin/python"
    
    if test_type == "all":
        subprocess.run([python_cmd, "-m", "pytest", "tests/", "-v"])
    elif test_type == "coverage":
        subprocess.run([python_cmd, "-m", "pytest", "tests/", "--cov=src", "--cov-report=html", "-v"])
        print("📊 Coverage report generated in htmlcov/")
    else:
        test_file = f"tests/test_{test_type}.py"
        if Path(test_file).exists():
            subprocess.run([python_cmd, "-m", "pytest", test_file, "-v"])
        else:
            print(f"❌ Test file not found: {test_file}")


def run_examples():
    """Run example scripts."""
    print("🚀 Running examples...")
    
    if os.name == 'nt':
        python_cmd = "venv\\Scripts\\python"
    else:
        python_cmd = "venv/bin/python"
    
    examples = [
        "examples/basic_completion.py",
        "examples/chat_session.py",
        "examples/chain_prompts.py"
    ]
    
    for example in examples:
        if Path(example).exists():
            print(f"\n▶️ Running {example}")
            try:
                subprocess.run([python_cmd, example], check=True)
            except subprocess.CalledProcessError:
                print(f"⚠️ {example} failed (likely missing API keys)")
        else:
            print(f"❌ Example not found: {example}")


def format_code():
    """Format code using black and isort."""
    print("🎨 Formatting code...")
    
    if os.name == 'nt':
        python_cmd = "venv\\Scripts\\python"
    else:
        python_cmd = "venv/bin/python"
    
    try:
        print("Running black...")
        subprocess.run([python_cmd, "-m", "black", "src/", "examples/", "tests/"], check=True)
        
        print("Running isort...")
        subprocess.run([python_cmd, "-m", "isort", "src/", "examples/", "tests/"], check=True)
        
        print("✅ Code formatting completed!")
    except subprocess.CalledProcessError:
        print("❌ Code formatting failed. Make sure black and isort are installed.")


def start_interactive():
    """Start an interactive Python session with framework imports."""
    print("🐍 Starting interactive session...")
    
    if os.name == 'nt':
        python_cmd = "venv\\Scripts\\python"
    else:
        python_cmd = "venv/bin/python"
    
    # Create a startup script
    startup_script = """
import sys
sys.path.append('.')

try:
    from src.llm import GPTClient, ClaudeClient
    from src.prompt_engineering import PromptTemplate, PromptManager, FewShotLearning, PromptChain
    from src.utils import Cache, RateLimiter, TokenCounter
    print("✅ GenAI Framework modules imported!")
    print("Available: GPTClient, ClaudeClient, PromptTemplate, PromptManager, FewShotLearning, PromptChain, Cache, RateLimiter, TokenCounter")
except ImportError as e:
    print(f"⚠️ Import error: {e}")
    print("Make sure the framework is properly installed")

import code
code.interact(local=locals())
"""
    
    subprocess.run([python_cmd, "-c", startup_script])


def show_status():
    """Show framework status and configuration."""
    print("📊 GenAI Framework Status")
    print("=" * 40)
    
    # Check virtual environment
    venv_exists = Path("venv").exists()
    print(f"Virtual Environment: {'✅' if venv_exists else '❌'}")
    
    # Check configuration files
    config_files = [
        "requirements.txt",
        "setup.py", 
        ".env",
        "config/model_config.yaml",
        "config/logging_config.yaml"
    ]
    
    print("\nConfiguration Files:")
    for file in config_files:
        exists = Path(file).exists()
        print(f"  {file}: {'✅' if exists else '❌'}")
    
    # Check API keys in environment
    print("\nAPI Keys:")
    api_keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
    for key in api_keys:
        value = os.getenv(key)
        status = "✅ Set" if value else "❌ Not set"
        print(f"  {key}: {status}")
    
    # Check example files
    print("\nExample Files:")
    examples = ["basic_completion.py", "chat_session.py", "chain_prompts.py"]
    for example in examples:
        path = f"examples/{example}"
        exists = Path(path).exists()
        print(f"  {example}: {'✅' if exists else '❌'}")
    
    # Check test files
    print("\nTest Files:")
    tests = ["test_llm.py", "test_prompt_engineering.py", "test_utils.py"]
    for test in tests:
        path = f"tests/{test}"
        exists = Path(path).exists()
        print(f"  {test}: {'✅' if exists else '❌'}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="GenAI Framework Management Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py setup                 # Set up development environment
  python main.py test                  # Run all tests
  python main.py test --type llm       # Run specific tests
  python main.py examples              # Run example scripts
  python main.py format                # Format code
  python main.py interactive           # Start interactive session
  python main.py status                # Show framework status
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Setup command
    setup_parser = subparsers.add_parser("setup", help="Set up development environment")
    
    # Test command
    test_parser = subparsers.add_parser("test", help="Run tests")
    test_parser.add_argument("--type", default="all", 
                            choices=["all", "coverage", "llm", "prompt_engineering", "utils"],
                            help="Type of tests to run")
    
    # Examples command
    examples_parser = subparsers.add_parser("examples", help="Run example scripts")
    
    # Format command
    format_parser = subparsers.add_parser("format", help="Format code")
    
    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Start interactive session")
    
    # Status command
    status_parser = subparsers.add_parser("status", help="Show framework status")
    
    args = parser.parse_args()
    
    # Check if we're in the right directory
    if not Path("requirements.txt").exists():
        print("❌ Please run this script from the GenAI framework root directory")
        return 1
    
    if not args.command:
        parser.print_help()
        return 0
    
    try:
        if args.command == "setup":
            success = setup_environment()
            return 0 if success else 1
        elif args.command == "test":
            run_tests(args.type)
        elif args.command == "examples":
            run_examples()
        elif args.command == "format":
            format_code()
        elif args.command == "interactive":
            start_interactive()
        elif args.command == "status":
            show_status()
        else:
            print(f"❌ Unknown command: {args.command}")
            return 1
            
        return 0
        
    except KeyboardInterrupt:
        print("\n⏹️ Operation cancelled by user")
        return 1
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
