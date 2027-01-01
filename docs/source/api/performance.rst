.. Copyright (c) 2022, Peter Lenz

   Distributed under the terms of the  BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

Compiler options for performance
================================

tmech evaluates an expression through templates, so the speed of the result
depends on how far the compiler inlines and unrolls them.

General
-------

- Build with ``-O3``. ``-march=native`` (or an explicit ``-march=`` for the
  nodes of a cluster) lets the compiler use the vector instructions of the
  CPU; a binary built with it may not run on an older CPU. Whether it helps
  depends on the kernel, so measure your own hot code with and without it.
- Write an expression, such as a material tangent, as one statement.
  Splitting it into ``=`` and several ``+=`` writes the result more than once;
  with the options below it is slower than the single statement with both
  compilers.
- ``-ffast-math`` gave no measurable gain in the outer-product benchmarks, and
  it removes the NaN and infinity checks that the eigenvalue decomposition and
  the isotropic tensor functions rely on. It is not recommended.

GCC
---

An expression with more than ``TMECH_MAX_TREE_NODES_UNROLL`` (16) tree nodes
is evaluated in a runtime loop instead of being unrolled. A material tangent
such as ``lambda*otimes(Ci,Ci) + a*(otimesu(Ci,Ci) + otimesl(Ci,Ci))`` has 17.
If a hot expression is larger than 16 nodes, define the limit as 32:

.. code:: cmake

    target_compile_definitions(your_target PRIVATE TMECH_MAX_TREE_NODES_UNROLL=32)

For the tmech test suite, 32 changed neither the compile time nor the binary
size measurably.

Clang
-----

At its default threshold, Clang does not inline the element-wise evaluation
of larger expressions: it becomes a separate function that is called for
every row. The result can be twice as slow as with GCC. Raise the inline
threshold for the source files that contain the hot code, for example the
material routines, and keep ``TMECH_MAX_TREE_NODES_UNROLL`` at its default:

.. code:: cmake

    set_source_files_properties(material.cpp PROPERTIES
        COMPILE_OPTIONS "-mllvm;-inline-threshold=1000")

With a larger node limit the unrolled code is too big for this threshold, and
the gain is lost unless the threshold is raised to about 5000. Avoid raising
the threshold for the whole project: for the tmech test suite, a threshold of
1000 made the code 1.5 times larger and the compile 1.5 to 1.8 times longer; a
threshold of 2000 made the code 2.6 times larger and doubled the compile time.

Example
-------

A compressible neo-Hookean update, the second Piola-Kirchhoff stress and the
tangent from the deformation gradient, in ns per call (``-O3 -march=native``,
GCC 13, Clang 18, AMD Ryzen 7 PRO 6850U):

============================================  =====  =====
Version                                        GCC    Clang
============================================  =====  =====
Handwritten loops                              58     52
tmech, default options                         66     132
tmech, ``TMECH_MAX_TREE_NODES_UNROLL=32``      59     118
tmech, ``-mllvm -inline-threshold=1000``              49
tmech, both                                           107
============================================  =====  =====
