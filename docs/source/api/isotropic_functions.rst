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
projector chains with confluent scalar divided differences. Dense storage grows
as ``Dim^(2+2*N)`` and the direction sum has ``N!`` terms.

Callers with cached eigenpairs can construct the same expression without
another eigensolve::

    auto pairs = tmech::eigen_decomposition(tmech::sym(A)).decompose_ascending();
    auto f = tmech::isotropic_tensor_function(pairs, tmech::isotropic_log{});

This overload owns its eigenvalues and projectors. For tensor input, value and
all derivative orders share the expression's first computed decomposition;
construct a new expression after changing the input. Function objects can be
stateful. For custom functions, provide ``apply(x)``, ``derivative(x)``,
``second_derivative(x)`` and, for higher confluent orders,
``derivative(x, order)``. The higher-order interface uses the same scalar
coefficient kernels and accuracy limits documented in ``docs/spectral-migration.md``.
