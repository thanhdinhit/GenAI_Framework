from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="genai-framework",
    version="1.0.0",
    author="GenAI Team",
    author_email="team@genai.com",
    description="A comprehensive Python framework for working with Large Language Models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/genai/genai-framework",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio>=0.21.0",
            "pytest-mock>=3.10.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
            "isort>=5.12.0",
        ],
        "redis": [
            "redis>=4.5.0",
        ],
        "jupyter": [
            "jupyter>=1.0.0",
            "matplotlib>=3.6.0",
            "seaborn>=0.12.0",
            "pandas>=1.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "genai-chat=examples.chat_session:main",
            "genai-test=examples.basic_completion:main",
            "genai-chain=examples.chain_prompts:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["config/*.yaml", "docs/*.md"],
    },
    project_urls={
        "Bug Reports": "https://github.com/genai/genai-framework/issues",
        "Source": "https://github.com/genai/genai-framework",
        "Documentation": "https://genai-framework.readthedocs.io/",
    },
)
