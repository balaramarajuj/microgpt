# microgpt

A small educational GPT implementation written in Python.

## Features
- Minimal transformer-style GPT architecture
- Lightweight configuration object
- Basic forward-pass test coverage

## Installation

From the repository root, install the package and dependencies:

```bash
pip install -e .
```

Or install the requirements directly:

```bash
pip install -r requirements.txt
```

## Running the model

You can import and use the model from Python:

```python
from Transformer import Pepper, GPTConfig

config = GPTConfig(block_size=64, n_layer=2, n_head=4, n_embd=128)
model = Pepper(config)
```

## Running tests

```bash
pytest
```

## Project structure

```text
microgpt/
├── Transformer/
│   ├── __init__.py
│   └── GPT/
│       ├── __init__.py
│       ├── pepper.py
│       └── pepperconfig.py
├── tests/
│   └── test_pepper.py
├── pyproject.toml
└── requirements.txt
```
