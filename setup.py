"""
SIMA-Inspired Minecraft Agent
A language-instructable AI agent for Minecraft based on DeepMind's SIMA architecture.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="minecraft-sima",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A SIMA-inspired language-instructable agent for Minecraft",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/minecraft-sima",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Games/Entertainment",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.30.0",
        "minerl>=0.4.4",
        "gymnasium>=0.28.0",
        "numpy>=1.24.0",
        "omegaconf>=2.3.0",
        "wandb>=0.15.0",
        "tqdm>=4.65.0",
        "einops>=0.6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.3.0",
        ],
    },
)
