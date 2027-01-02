.. Copyright (c) 2022, Peter Lenz

   Distributed under the terms of the  BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

Isotropic tensor functions
==========================

``tmech`` implements isotropic tensor functions -- ``exp``, ``log``, ``sqrt``,
``pow``, and positive/negative part operators -- via spectral decomposition
(Miehe 1993; Miehe and Lambrecht 2001). Given a symmetric rank-2 tensor
:math:`\mathbf{A}`, the library computes its eigenvalues :math:`\lambda_i` and
eigenvectors :math:`\mathbf{n}_i`, applies the scalar function to each
eigenvalue, and reconstructs the tensor result:

.. math::

    f(\mathbf{A}) = \sum_{i} f(\lambda_i)\, \mathbf{n}_i \otimes \mathbf{n}_i

First and second derivatives are computed analytically using the eigenbasis,
with proper treatment of repeated eigenvalues to avoid singularities. These
functions integrate with the :doc:`symbolic differentiation
<symbolic_differentiation>` module, enabling automatic tangent computation for
models involving tensor logarithms or exponentials.

Reuse one spectral decomposition for all derivative orders by retaining the
function expression::

    auto f = tmech::isotropic_tensor_function(A, tmech::isotropic_log{});
    tmech::tensor<double, 3, 2> value(f);
    auto first = f.derivative<1>();   // rank 4
    auto third = f.derivative<3>();   // rank 8

``derivative<N>()`` returns a tensor of rank ``2 + 2*N`` for a positive
compile-time order. ``derivative()`` and ``second_derivative()`` remain aliases
for orders one and two. The result acts on symmetric directions; each input
pair has minor symmetry and exchanging direction pairs leaves it unchanged.
The higher-order Daleckii--Krein formula sums all direction permutations of
projector chains with confluent scalar divided differences. Orders above two
are evaluated in eigenvector coordinates, where every projector is diagonal:
one divided difference per multiset of eigenvalue indices, the symmetrization
and the ``N!`` direction orders over the sparse chain entries, then one
rotation per index into the global basis (about ``(2+2*N) * Dim^(3+2*N)``
operations). Dense storage still grows as ``Dim^(2+2*N)``.

Tensor derivatives of every order are ``noexcept``: non-finite eigenvalues
give NaN coefficients rather than exceptions. The scalar
``confluent_divided_difference`` validates its points and throws
``std::invalid_argument`` for empty or non-finite input. The non-finite checks
read the exponent bits under ``-ffast-math`` / ``-ffinite-math-only``, so they
still hold there; later arithmetic is not guaranteed under those flags.

Callers with cached eigenpairs can construct the same expression without
another eigensolve::

    auto pairs = tmech::eigen_decomposition(tmech::sym(A)).decompose_ascending();
    auto f = tmech::isotropic_tensor_function(pairs, tmech::isotropic_log{});

This overload copies its eigenvalues and projectors, so later changes to
``pairs`` do not affect ``f``.

.. note::

   Do not modify the input tensor after constructing the expression. An lvalue
   input is held by reference, and the eigendecomposition is computed on first
   use (the value or any derivative) and then reused by all later calls. A
   change to the input is therefore picked up only if nothing has been
   evaluated yet, so results depend on call order. Construct a new expression
   for the new input instead.

Function objects can be stateful. For custom functions, provide ``apply(x)``, ``derivative(x)`` and
``second_derivative(x)``. Orders above two also need ``derivative(x, order)``
or a specialization of ``tmech::isotropic_series_traits``; otherwise
``derivative<N>()`` fails to compile. Every tensor derivative contains the
fully repeated path ``[f; l_i, ..., l_i]``, so distinct-node recursion cannot
replace the confluent limit, whatever the eigenvalues.

Two traits are extension points for custom functions. A specialization of
``tmech::isotropic_divided_difference_traits<F>`` supplies closed forms
``first(f, a, b)`` and ``second(f, a, b, c)`` for sorted nodes (derive from
``tmech::detail::isotropic_generic_divided_difference<F>`` to keep one
default). A specialization of ``tmech::isotropic_series_traits<F>`` supplies
the Taylor coefficients used for clustered nodes. The built-in log, exp and
sqrt use both; their accuracy limits are documented in
``docs/spectral-migration.md``.

``tmech::confluent_derivative(f, x, n)`` is ``[f; x, ..., x]`` with ``n + 1``
equal points. It takes the same path as
``tmech::confluent_divided_difference`` (including the traits above), so both
return the same bits for finite ``x``. This holds for one tmech revision and
one set of compiler flags, not under ``-ffast-math`` or between builds with
different floating-point contraction (FMA) settings.
