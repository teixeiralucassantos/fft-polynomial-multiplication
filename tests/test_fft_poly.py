import random

from fft_polynomial_multiplication import multiply_polynomials


def _brute_force(a, b):
    result = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            result[i + j] += ai * bj
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


class TestMultiplyPolynomials:
    def test_a_simple_known_product(self):
        assert multiply_polynomials([1, 2], [3, 4]) == [3, 10, 8]

    def test_multiplying_by_a_constant_scales_every_coefficient(self):
        assert multiply_polynomials([1, 2, 3], [5]) == [5, 10, 15]

    def test_an_empty_polynomial_gives_an_empty_product(self):
        assert multiply_polynomials([], [1, 2, 3]) == []

    def test_multiplying_by_zero_gives_zero(self):
        assert multiply_polynomials([0], [0]) == [0]
        assert multiply_polynomials([0], [1, 2, 3]) == [0]

    def test_negative_coefficients_work(self):
        # (2 - x) * (3 + x) = 6 - x - x^2
        assert multiply_polynomials([2, -1], [3, 1]) == [6, -1, -1]

    def test_trailing_zero_coefficients_in_the_result_are_stripped(self):
        # (1 - x) * (1 + x) = 1 - x^2, the x term cancels to zero
        result = multiply_polynomials([1, -1], [1, 1])
        assert result == [1, 0, -1]

    def test_sizes_not_already_a_power_of_two_are_handled(self):
        a = [1, 2, 3, 4, 5]
        b = [6, 7, 8]
        assert multiply_polynomials(a, b) == _brute_force(a, b)


class TestRandomStressAgainstBruteForce:
    def test_many_random_polynomials_match_direct_convolution(self):
        """The core correctness property: the FFT-based product
        must exactly match a direct O(n^2) convolution, across
        many random polynomials of varying size - this is exactly
        what would catch a bug in the recursive split, the
        twiddle-factor sign for the inverse transform, or the
        final rounding step."""
        rng = random.Random(1)
        for _ in range(200):
            n = rng.randint(1, 20)
            m = rng.randint(1, 20)
            a = [rng.randint(-20, 20) for _ in range(n)]
            b = [rng.randint(-20, 20) for _ in range(m)]
            assert multiply_polynomials(a, b) == _brute_force(a, b)
