## What we are building

A Simple Attention Mechanism

Now let's implement the central concept ourselves.

Rather than immediately building a complete Transformer model, we'll implement single-head causal self-attention.

This will allow you to understand:
- Query, Key and Value projections.
- Attention score calculation.
- Scaling.
- Softmax.
- Causal masking.
- Weighted value aggregation.
We will use PyTorch.

## Project structure

```text
transformer-attention/
│
├── .venv/
├── examples/
│   └── attention_demo.py
│
└── requirements.txt
```

## Understanding the implementation
```text
Code	                    Purpose

nn.Linear()	                Creates learned Q, K and V projections
queries	                    Represents what each position is looking for
keys	                    Represents what each position offers for matching
values	                    Contains information to be combined
torch.matmul()	            Calculates attention scores
math.sqrt()	                Applies the scaling factor
masked_fill()	            Prevents attention to future positions
F.softmax()	               Produces attention weights
Final matrix multiplication	Produces the attention output
```

## What about production implementations?

The implementation above is deliberately educational.

In production, you generally use optimised Transformer components rather than manually calculating every attention matrix.

For example, PyTorch provides:
```text
torch.nn.functional.scaled_dot_product_attention
```
It accepts Query, Key and Value tensors and supports causal attention, masks and optimised execution backends. 
PyTorch 2.15 documentation+1

## A simplified usage example is:
```python
import torch.nn.functional as F

# Queries, keys and values:
# [batch, sequence_length, embedding_dim]

output = F.scaled_dot_product_attention(
    queries.unsqueeze(1),
    keys.unsqueeze(1),
    values.unsqueeze(1),
    is_causal=True,
).squeeze(1)
```