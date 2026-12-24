# fft-polynomial-multiplication

Polynomial multiplication via the Fast Fourier Transform - built
entirely from scratch - multiplying two degree-`n` polynomials in
O(n log n) instead of the O(n^2) a direct convolution would take.

## Decisions worth knowing

- **Point-value representation is what makes this fast**: a
  polynomial is fully determined by its values at enough distinct
  points, and multiplying two polynomials *at the same points* is
  then just pointwise multiplication - O(n). The FFT is what makes
  evaluating at the right points (the complex n-th roots of unity)
  and interpolating back both cheap.
- **The recursive split** evaluates a polynomial's even- and
  odd-indexed coefficients separately, each at the squares of the
  n-th roots of unity - which land on exactly the n/2-th roots of
  unity, the fact that makes the recursion productive (shrinking by
  half each level) rather than circular.
- **The inverse transform is the same algorithm** with the
  conjugate (reciprocal-angle) roots of unity, followed by dividing
  by `n` - no separate interpolation routine needed.
- **Final rounding**: since this project's inputs are integer
  coefficients, the floating-point round trip through complex FFT
  leaves small numerical error, so results are rounded to the
  nearest integer before trailing zero coefficients are stripped.

## Usage

```python
from fft_polynomial_multiplication import multiply_polynomials

multiply_polynomials([1, 2], [3, 4])   # [3, 10, 8]  ->  (1 + 2x)(3 + 4x) = 3 + 10x + 8x^2
```

## Tests

`pytest` (8 tests) plus an end-to-end demo: multiplying two large
integers represented as digit-coefficient polynomials (resolving
carries afterward, exactly how fast big-integer multiplication
works in practice) checked against Python's own `*`, a non-power-
of-two-sized case, and 200 random polynomial pairs matched against
direct O(n^2) convolution.

- `test_many_random_polynomials_match_direct_convolution` is the
  strongest available correctness check - confirming the FFT-based
  product exactly matches direct convolution across many random
  polynomials, which is exactly what would catch a bug in the
  recursive split, the twiddle-factor sign for the inverse
  transform, or the final rounding step.

## Known limitations

- Only works correctly for integer (or otherwise exactly
  recoverable) coefficients, since it relies on rounding away
  floating-point error at the end - true floating-point polynomial
  multiplication would need to skip that rounding and accept the
  FFT's inherent numerical error.
- The recursive FFT implementation is simpler to read than an
  iterative in-place (bit-reversal) version, at the cost of extra
  list allocations per recursive call.
