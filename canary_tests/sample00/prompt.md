# Prompt

## Task Description / 과제 설명

Implement a Python function `int_cos_2(x_begin, x_end, n)` that performs 2nd-order numerical integration (Simpson's rule) of the cosine function on the interval [x_begin, x_end] divided into `n` equal sub-intervals.

## Input Specification / 입력 사양

- `x_begin` (float): lower bound of the integral, in radians
- `x_end` (float): upper bound of the integral, in radians
- `n` (int): number of equal-width sub-intervals; always an even number

## Output Specification / 출력 사양

Return a `dict` with two keys:

- `'a_array_2'`: a `numpy.ndarray` of length `n // 2`. Each element is the Simpson approximation of the area under one parabola fitted through three consecutive grid points. Pairs do not overlap.
- `'area_2'`: a `float` equal to the sum of `a_array_2`.

## Constraints / 제약 조건

- The grid has `n + 1` evenly-spaced points from `x_begin` to `x_end`, so spacing is `dx = (x_end - x_begin) / n`.
- For each parabola spanning points `(x_{i-1}, x_i, x_{i+1})` with `i = 1, 3, 5, ...`, the Simpson area is `(dx / 3) * (f(x_{i-1}) + 4 * f(x_i) + f(x_{i+1}))` where `f(x) = cos(x)`.
- Use `numpy` for the grid and the per-parabola array. Return `'area_2'` as a Python `float`.

## Examples / 예시

For `x_begin = 0`, `x_end = math.pi`, `n = 4`: the analytic integral of cos(x) is `sin(pi) - sin(0) = 0`. `'a_array_2'` has length 2; `'area_2'` is close to 0 (Simpson is exact for cos with enough intervals; small numerical error expected).
