"""Setup script for ai-model-router."""

from setuptools import setup, find_packages

setup(
    name="ai-model-router",
    version="1.0.0",
    description="Intelligent AI model routing system. Routes requests to the optimal model based on task type, cost, latency, and reliability.",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="AXA3743",
    author_email="AXA3743@users.noreply.github.com",
    url="https://github.com/AXA3743/ai-model-router",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "fastapi>=0.100.0",
        "uvicorn>=0.23.0",
        "httpx>=0.25.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-asyncio>=0.21",
            "ruff>=0.1.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    entry_points={
        "console_scripts": [
            "ai-router=server:main",
        ],
    },
)
