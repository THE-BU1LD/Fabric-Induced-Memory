# Fabric-Induced Memory (FIM)

A Python/PyTorch research framework for studying structured latent memory in sequence models: trace storage, retrieval, salience, dynamical operators and long-horizon forecasting.

## Quick start

In a fresh Python virtual environment:

```bash
python -m pip install -e . pytest
python -m pytest -q
```

These tests check the implementation. They do not launch the held scientific campaign or establish forecasting efficacy.

## Explore the code

- [Model](fim/models/fim_model.py)
- [Dynamics and integration](fim/core/)
- [Memory and retrieval](fim/memory/)
- [Experiment runner](fim_experiments/)
- [Source history and computational guide](COMPUTATIONAL_GUIDE.md)

## Research status

The prior shared-minibatch study is historical; the trajectory-isolated confirmatory protocol remains separate. Read [research truth](RESEARCH_TRUTH.md) before interpreting results. [Full project reference](PROJECT_REFERENCE.md)
