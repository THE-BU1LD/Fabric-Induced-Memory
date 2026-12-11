# Fabric-Induced Memory (FIM)

FIM explores whether a neural model can retain useful information from earlier states through a structured memory bank. It includes trace retrieval, numerical dynamics and forecasting experiments.

## Run the tests

```bash
python -m pip install -e . pytest
python -m pytest -q
```

[Model](fim/models/fim_model.py) · [Memory](fim/memory/) · [Dynamics](fim/core/) · [Experiments](fim_experiments/)

The initial experiments had mixed results and the historical shared-memory study has limitations. See [research results](RESEARCH_TRUTH.md), [development history](COMPUTATIONAL_GUIDE.md) and [detailed documentation](PROJECT_REFERENCE.md).
