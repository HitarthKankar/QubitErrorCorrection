from setuptools import setup, find_packages

setup(
    name="qubit",
    version="0.1.0",
    packages=find_packages(exclude=["scripts", "experiments", "data", "artifacts"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0,<3.0",
        "numpy>=1.24,<3.0",
        "stim>=1.13",
        "pymatching>=2.2",
        "pyyaml>=6.0",
        "tqdm>=4.65",
    ],
)
