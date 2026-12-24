"""Polynomial multiplication via the Fast Fourier Transform -
built from scratch - multiplying two degree-`n` polynomials in
O(n log n) instead of the O(n^2) a direct convolution would take.

## Why FFT speeds up polynomial multiplication

Multiplying two polynomials by convolving their coefficients is
O(n^2). But a polynomial is also fully determined by its values at
enough distinct points (**point-value representation**), and
multiplying two polynomials *at the same points* is then just
pointwise multiplication - O(n). The FFT is what makes evaluating
a polynomial at the right `n` points (and interpolating back)
cheap: it evaluates a degree-`(n-1)` polynomial at all `n` complex
n-th roots of unity in O(n log n), by recursively splitting it
into its even- and odd-indexed coefficients (each evaluated at the
squares of those roots of unity, which land on just the n/2-th
roots of unity - the key fact that makes the recursion productive
rather than circular).

## The multiplication pipeline

1. **Pad** both coefficient lists with zeros up to a power of two
   at least as large as the sum of their degrees plus one (so the
   product's degree fits without wraparound).
2. **FFT** both padded polynomials to point-value form at the
   roots of unity.
3. **Multiply pointwise** - this is where convolution turns into
   a single O(n) elementwise product.
4. **Inverse FFT** back to coefficient form (the same algorithm,
   using the conjugate roots of unity and dividing by `n`).
5. **Round** to the nearest integer and strip trailing zero
   coefficients, since the inputs here are integer coefficients
   and the FFT's floating-point round trip leaves small numerical
   error.
"""

from __future__ import annotations

import cmath

__all__ = ["multiply_polynomials"]


def _fft(coefficients: list[complex], invert: bool) -> list[complex]:
    n = len(coefficients)
    if n == 1:
        return coefficients

    even = _fft(coefficients[0::2], invert)
    odd = _fft(coefficients[1::2], invert)

    result = [0j] * n
    angle_sign = 1 if invert else -1
    for k in range(n // 2):
        twiddle = cmath.exp(angle_sign * 2j * cmath.pi * k / n) * odd[k]
        result[k] = even[k] + twiddle
        result[k + n // 2] = even[k] - twiddle

    return result


def _next_power_of_two(n: int) -> int:
    power = 1
    while power < n:
        power *= 2
    return power


def multiply_polynomials(a: list[int], b: list[int]) -> list[int]:
    """Multiplies two polynomials given as coefficient lists
    (index `i` holds the coefficient of `x^i`), returning their
    product's coefficients, via FFT-based convolution."""
    if not a or not b:
        return []

    result_degree = len(a) + len(b) - 1
    size = _next_power_of_two(result_degree)

    padded_a = [complex(c) for c in a] + [0j] * (size - len(a))
    padded_b = [complex(c) for c in b] + [0j] * (size - len(b))

    transformed_a = _fft(padded_a, invert=False)
    transformed_b = _fft(padded_b, invert=False)
    pointwise = [x * y for x, y in zip(transformed_a, transformed_b)]

    coefficients = _fft(pointwise, invert=True)
    result = [round((c / size).real) for c in coefficients[:result_degree]]

    while len(result) > 1 and result[-1] == 0:
        result.pop()

    return result
