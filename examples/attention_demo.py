
"""Demonstrate single-head causal self-attention using PyTorch."""

import math

import torch
from torch import nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """A simplified single-head causal self-attention layer."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim

        # Learned projections for queries, keys and values.
        self.query = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False,
        )

        self.key = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False,
        )

        self.value = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False,
        )

    def forward(self, inputs: torch.Tensor):
        """
        Args:
            inputs: Tensor shaped [batch, sequence, embedding_dim].

        Returns:
            Attention output and attention weights.
        """

        _, sequence_length, _ = inputs.shape

        # Project input representations into Q, K and V.
        queries = self.query(inputs)
        keys = self.key(inputs)
        values = self.value(inputs)

        # Calculate scaled attention scores.
        scores = torch.matmul(
            queries,
            keys.transpose(-2, -1),
        ) / math.sqrt(self.embedding_dim)

        # Mask future positions.
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=inputs.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        scores = scores.masked_fill(
            causal_mask,
            float("-inf"),
        )

        # Convert scores into attention weights.
        attention_weights = F.softmax(
            scores,
            dim=-1,
        )

        # Combine value vectors using attention weights.
        output = torch.matmul(
            attention_weights,
            values,
        )

        return output, attention_weights


def main() -> None:
    torch.manual_seed(42)

    batch_size = 2
    sequence_length = 5
    embedding_dim = 16

    # Placeholder input vectors.
    # These are not real token embeddings.
    inputs = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim,
    )

    attention = CausalSelfAttention(
        embedding_dim=embedding_dim,
    )

    output, weights = attention(inputs)

    print("Input shape:")
    print(inputs.shape)

    print("\nAttention output shape:")
    print(output.shape)

    print("\nAttention weights shape:")
    print(weights.shape)

    print("\nAttention weights for first example:")
    print(weights[0].detach().round(decimals=3))

    # Confirm that future tokens receive zero attention.
    future_weights = weights.triu(
        diagonal=1
    )

    assert torch.allclose(
        future_weights,
        torch.zeros_like(future_weights),
    )

    print("\nCausal masking verified successfully.")


if __name__ == "__main__":
    main()
