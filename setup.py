"""Setup configuration for Fama-French Alpha Model package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="fama-french-alpha-model",
    version="1.0.0",
    author="tashrifulkabir34-lang",
    author_email="tashrifulkabir34@github.com",
    description="Fama-French Three-Factor Alpha Model with HAC regression and factor dashboards",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/tashrifulkabir34-lang/fama-french-alpha-model",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=requirements,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Office/Business :: Financial",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    entry_points={
        "console_scripts": [
            "ff3-model=run_analysis:main",
        ],
    },
)
