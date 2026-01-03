"""
In Core concept of SSM uses RNN, RNN are not parallelizabe due to their seuqntil nature.
In SSM the operations are linear, we can use associative property, forming a tree structure,
reducing the steps from L to log(L).

====
This is implementaion of Parallel Scan Via Doubling (Hillis-Steele).
===
"""

import torch
import torch.nn.functional as F


def parallel_scan(a, x):
    """
    Simulates a parallel scan operation for recurrence:
    h_t = a_t * h_(t-1) + X_T

    Args:
        a: Tensor of shape (Batch, length, dim), The decay or transition term.
        x: Tensor of shape (Batch, lenght, dim), Input

    Returns:
        h: Tensor fo shape (Batch, length, dim), The hidden states
    """
    L = a.size(1)

    a_curr = a.clone()
    x_curr = x.clone()

    i = 1
    while i < L:
        # Shift by 2^i steps, padding with the identity element of each
        # operation: 1 for the multiplicative decay, 0 for the additive input.
        a_prev = torch.cat(
            [torch.ones_like(a_curr[:, :i]), a_curr[:, :-i]],
            dim=1
        )

        x_prev = torch.cat(
            [torch.zeros_like(x_curr[:, :i]), x_curr[:, :-i]],
            dim=1
        )

        # combine the transition matrices and accumulate input
        x_curr = a_curr * x_prev + x_curr
        a_curr = a_curr * a_prev

        i *= 2

    return x_curr


def sequential_scan(a, x):
    """
    Just for testing purposes, a sequential scan implementation
    """
    B, L, D = x.size()
    h = torch.zeros(B, D, device = x.device, dtype = x.dtype)
    h_all = []

    for t in range(L):
        h = a[:, t] * h + x[:, t]
        h_all.append(h)

    return torch.stack(h_all, dim =1)
