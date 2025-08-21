#!/usr/bin/env python3
"""
GenAI Framework Setup and Validation Script
"""

import os
import sys
import shutil
from pathlib import Path
import subprocess

def print_header(title):
    """Print formatted header."""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)

def print_status(message, status):
    """Print status message."""
    symbol = "✅" if status else "❌"
    print(f"{symbol} {message}")

def check_python_version():
    """Check Python version."""
    print_header("Python Version Check")
    
    if sys.version_info >= (3, 9):
        print_status(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}", True)
        return True
    else:
        print_status(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} (Requires 3.9+)", False)
        return False

def create_directories():
    """Create necessary directories."""
    print_header("Creating Directories")
    
    directories = [
        "data", "logs", "cache", "chroma_db", 
        "embedding_cache", "faiss_indexes", "temp"
    ]
    
    success = True
    for directory in directories:
        try:
            Path(directory).mkdir(exist_ok=True)
            print_status(f"Directory: {directory}", True)
        except Exception as e:
            print_status(f"Directory: {directory} - {str(e)}", False)
            success = False
    
    return success

def setup_environment():
    """Setup environment file."""
    print_header("Environment Configuration")
    
    if not os.path.exists(".env"):
        try:
            shutil.copy("env.example", ".env")
            print_status("Created .env from env.example", True)
            print("⚠️  Please edit .env file with your API keys before running the application")
            return True
        except Exception as e:
            print_status(f"Failed to create .env: {str(e)}", False)
            return False
    else:
        print_status(".env file already exists", True)
        return True

def check_configuration_files():
    """Check for required configuration files."""
    print_header("Configuration Files")
    
    required_files = [
        "requirements.txt",
        "env.example", 
        "config/model_config.yaml",
        "config/logging_config.yaml",
        "config/prompt_templates.yaml"
    ]
    
    all_exist = True
    for file_path in required_files:
        exists = Path(file_path).exists()
        print_status(file_path, exists)
        if not exists:
            all_exist = False
    
    return all_exist

def check_api_keys():
    """Check for API keys in environment."""
    print_header("API Keys")
    
    # Load .env file if it exists
    if os.path.exists(".env"):
        from dotenv import load_dotenv
        load_dotenv()
    
    api_keys = {
        "OPENAI_API_KEY": "OpenAI API Key",
        "ANTHROPIC_API_KEY": "Anthropic API Key"
    }
    
    any_set = False
    for key, description in api_keys.items():
        value = os.getenv(key)
        is_set = value is not None and value.strip() and not value.startswith("your_")
        print_status(description, is_set)
        if is_set:
            any_set = True
    
    return any_set

def check_source_files():
    """Check for main source files."""
    print_header("Source Files")
    
    important_files = [
        "main.py",
        "api_server.py", 
        "src/llm/gpt_client.py",
        "src/llm/claude_client.py",
        "src/utils/vector_store.py",
        "src/utils/embeddings.py",
        "src/rag/__init__.py"
    ]
    
    all_exist = True
    for file_path in important_files:
        exists = Path(file_path).exists()
        print_status(file_path, exists)
        if not exists:
            all_exist = False
    
    return all_exist

def check_docker_files():
    """Check for Docker configuration files."""
    print_header("Docker Configuration")
    
    docker_files = [
        "Dockerfile",
        "docker-compose.yml",
        ".dockerignore",
        "docker-run.sh",
        "docker-run.ps1"
    ]
    
    all_exist = True
    for file_path in docker_files:
        exists = Path(file_path).exists()
        print_status(file_path, exists)
        if not exists:
            all_exist = False
    
    return all_exist

def install_dependencies():
    """Install Python dependencies."""
    print_header("Installing Dependencies")
    
    try:
        print("Installing Python packages...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], capture_output=True)
        print_status("Dependencies installed", True)
        return True
    except subprocess.CalledProcessError as e:
        print_status(f"Failed to install dependencies: {e}", False)
        return False
    except Exception as e:
        print_status(f"Error during installation: {e}", False)
        return False

def run_basic_tests():
    """Run basic import tests."""
    print_header("Basic Import Tests")
    
    test_imports = [
        ("src.llm.base", "LLM Base Classes"),
        ("src.utils.cache", "Cache Utilities"),
        ("src.utils.logger", "Logger Utilities"),
        ("src.prompt_engineering.templates", "Prompt Templates")
    ]
    
    all_passed = True
    for module, description in test_imports:
        try:
            __import__(module)
            print_status(description, True)
        except ImportError as e:
            print_status(f"{description}: {e}", False)
            all_passed = False
        except Exception as e:
            print_status(f"{description}: {e}", False)
            all_passed = False
    
    return all_passed

def main():
    """Main setup function."""
    print("🚀 GenAI Framework Setup & Validation")
    print("This script will check and setup your GenAI Framework installation.")
    
    # Run all checks
    checks = [
        ("Python Version", check_python_version),
        ("Directories", create_directories),
        ("Environment", setup_environment),
        ("Configuration Files", check_configuration_files),
        ("Source Files", check_source_files),
        ("Docker Files", check_docker_files),
        ("API Keys", check_api_keys),
    ]
    
    results = {}
    for name, check_func in checks:
        results[name] = check_func()
    
    # Optional dependency installation
    if results.get("Python Version", False) and results.get("Configuration Files", False):
        install_choice = input("\nInstall Python dependencies? (y/n): ").lower().strip()
        if install_choice in ['y', 'yes']:
            results["Dependencies"] = install_dependencies()
            
            # Run basic tests if dependencies were installed
            if results.get("Dependencies", False):
                results["Import Tests"] = run_basic_tests()
    
    # Summary
    print_header("Setup Summary")
    
    total_checks = len(results)
    passed_checks = sum(1 for result in results.values() if result)
    
    for name, result in results.items():
        print_status(name, result)
    
    print(f"\nPassed: {passed_checks}/{total_checks} checks")
    
    if passed_checks == total_checks:
        print("\n🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Edit .env file with your API keys")
        print("2. Run: python api_server.py")
        print("3. Access Swagger UI: http://localhost:8000/docs")
        print("4. Or run with Docker: ./docker-run.sh start")
    else:
        print(f"\n⚠️  Setup completed with {total_checks - passed_checks} issues.")
        print("Please address the failed checks before proceeding.")
    
    return passed_checks == total_checks

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nUnexpected error during setup: {e}")
        sys.exit(1)
