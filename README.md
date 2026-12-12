# Fabric-Induced Memory (FIM)

Can a neural network use stored traces of earlier states to predict what happens next? The [model](fim/models/fim_model.py) writes traces to a [memory bank](fim/memory/trace_bank.py) and [retrieves](fim/memory/retrieval.py) relevant traces during prediction.

## Delayed recall

In the [saved delayed-recall runs](RESEARCH_TRUTH.md), DeepONet had the lowest rollout mean squared error. FIM finished close to the shape-aware MLP. Lower values indicate more accurate predictions over the rollout.

| Model | Rollout MSE |
| --- | ---: |
| DeepONet | 0.15795 |
| Shape-aware MLP | 0.19657 |
| FIM | 0.19758 |
| Transformer | 0.24902 |
| Selective SSM | 0.30469 |

This comparison alone cannot isolate the effect of memory. The historical study shared memory across examples in a minibatch, so its results cannot establish what happens when each trajectory has its own memory.

## What happens on a memory lookup?

The [empty-bank path](fim/memory/retrieval.py#L60-L85) returns a zero context and no indices. This lets the model make its first prediction before any traces exist.

When traces are available, [retrieval](fim/memory/retrieval.py#L87-L115) compares normalized queries and keys. Salience raises a trace’s score and age lowers it. If two traces have equal similarity and salience, a positive recency weight favors the newer trace. The optional top-k step limits how many traces contribute.

## Run the tests

From the repository root in a Python 3.10+ environment, run

```bash
python -m pip install -e . pytest
python -m pytest -q
```

[Dynamics](fim/core/) · [Experiments](fim_experiments/) · [Development history](COMPUTATIONAL_GUIDE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
