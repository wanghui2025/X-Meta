"""Install the core X-Meta workflows; research data and weights are external."""
from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent

setup(
    name="gutclip",
    version="0.1.0",
    description="X-Meta abundance representation, sequence alignment and profile generation",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=">=3.9",
    packages=find_packages(include=["gutclip", "gutclip.*"]),
    install_requires=[
        "torch>=2.5.1,<2.6",
        "torch-geometric>=2.6.1,<2.7",
        "numpy>=2.0.1,<2.1",
        "pandas>=2.2.3,<2.3",
        "omegaconf>=2.3.0,<2.4",
        "PyYAML>=6.0.2,<7",
        "tqdm>=4.67.1,<5",
        "ete3>=3.1.3,<4",
        "tensorboard>=2.19.0,<2.20",
    ],
    extras_require={
        "sequence": ["transformers>=4.51.3,<4.52", "biopython>=1.85,<1.86"],
        "parquet": ["pyarrow>=17"],
        "dev": ["pytest>=8.4.2,<9"],
    },
)
