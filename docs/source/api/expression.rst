.. Copyright (c) 2022, Peter Lenz

   Distributed under the terms of the  BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

.. _lazy-evaluation:


Expressions and lazy evaluation
===============================

`tmech` is based on metaprogramming technique `expression templates`.
It allows you to build expressions with no temporary evaluation.

Expressions
-----------

Assume ``a``, ``b`` and ``c`` are tensors of *same dimension and rank*, the return type of an expression such as ``a + b - c`` is **not an tensor**.
The result is an ``tensor_expression_wrapper`` which offers a basic interface but normally does not hold any value. 
Such expressions can be used to build more complex expressions:

.. code::

    auto f = a + b - c;
    auto f2 = d + 2 * f;

The expression engine avoids for basic aretmetics (+, -, outer products, basis arrangement, and scalar multiplication) the evaluation of intermediate 
results and their storage in temporary tensors. Assuming ``X``and ``Y`` are second order tensors with dimension ``dim`` and ``z`` is a scalar,

.. code::

    tmech::tensor<double, 3, 2> R = X + z*Y

will produce quite the same assembly as the following loop:

.. code::

    tmech::tensor<double, 3, 2> res;
    for(size_t i = 0; i < Dim; ++i){
    	for(size_t j = 0; j < Dim; ++j){
        	R(i, j) = X(i, j) + z*Y(i, j);
        }
    }

Lazy evaluation
---------------

An expression such as ``X + z*Y`` does not hold the result. This
allows to operate symbolically and only compute the result for the indices of interest:

.. code::

    auto F = X + Y;

    double first_res = F(0,0);
    double second_res = F(2,2);
    // Only two values have been computed

That means if you use the same expression in two assign statements, the computation of the expression will be done twice. Depending on the complexity of the computation
and the size of the data, it might be convenient to store the result of the expression in a temporary variable:

.. code::

    tmech::tensor<double, 2, 3> tmp = X + Y;
    tmech::tensor<double, 2, 3> res1 = tmp + 2 * X;
    tmech::tensor<double, 2, 3> res2 = tmp - 2 * X;

One expression or several statements
------------------------------------

A sum written as one expression is evaluated in one pass over the result.
The same sum split into several statements passes over the result once per
statement, and the compiler cannot merge the statements, because a scalar
factor is read through a reference that may point into the result. For the
fourth order elasticity tensor

.. code::

    // one expression: one pass
    C = l*tmech::otimes(I, I) + m*(tmech::otimesu(I, I) + tmech::otimesl(I, I));

    // split: three passes, about 1.5 to 3 times as long
    C  = l*tmech::otimes(I, I);
    C += m*tmech::otimesu(I, I);
    C += m*tmech::otimesl(I, I);

Both give the same values. Where a sum is evaluated often, write it as one
expression.

Aliasing: temporary evaluation
------------------------------

.. warning::

	When the assignment target also appears on the right-hand side of a contraction
	(``operator*``, ``dcontract``, ``inner_product``), wrap the right-hand side in ``tmech::eval``.
	Otherwise the result is **silently wrong**.

	.. code::

		o = tmech::eval(s*o);      // not: o = s*o;

A contraction writes straight into the target while it still reads its operands.
No temporary is used, for performance. Whether a statement without ``tmech::eval``
happens to give the right numbers depends on the compiler, the flags and xsimd,
so do not rely on a test of one build.

Affected forms
~~~~~~~~~~~~~~

A form is affected when an operand of the contraction is the target itself, read in place
(a tensor or an adaptor that is not transposed, not reordered by the choice of contracted
indices, and not part of a lazy expression).
This holds for adaptors that view the same memory as well.

.. code::

	tmech::tensor<double, 3, 1> v;
	tmech::tensor<double, 3, 2> o, s, a, b;
	tmech::tensor<double, 3, 4> O, A;
	...
	// target as left operand
	o = tmech::eval(o*s);
	v = tmech::eval(v*o);
	o = tmech::eval(tmech::dcontract(o, A));
	O = tmech::eval(O*s);
	// target as right operand
	o = tmech::eval(s*o);
	v = tmech::eval(o*v);
	o = tmech::eval(tmech::dcontract(A, o));
	O = tmech::eval(tmech::dcontract(A, O));
	// target as both operands
	o = tmech::eval(o*o);
	O = tmech::eval(tmech::dcontract(O, O));
	// the other operand is an expression, the target is still read in place
	o = tmech::eval((o + a)*o);
	o = tmech::eval(o*(o + a));
	o = tmech::eval(o*tmech::trans(o));
	o = tmech::eval((o*s)*o);
	o = tmech::eval(tmech::dcontract(tmech::otimes(a, b), o));

Safe forms
~~~~~~~~~~

These need no ``tmech::eval``:

- the target only occurs in operands that are copied or evaluated before the contraction
  runs, such as ``o = tmech::trans(o)*s``, ``o = (o + a)*s``, ``o = (s*o)*a`` or
  ``O = tmech::otimes(tmech::dcontract(O, a), b)``
- the contraction is a term of a larger expression, such as ``o = a + s*o``, or
  ``o += s*o``
- the other directly evaluated functions ``inv``, ``adj``, ``cof`` and ``pow``,
  such as ``o = tmech::inv(o)``

When in doubt, use ``tmech::eval``: it is never wrong.

Element-wise expressions
~~~~~~~~~~~~~~~~~~~~~~~~

Expressions that are evaluated entry by entry write straight into the target, too.
``X = 2*X`` is harmless, because every entry only depends on itself, but a reordering
such as

.. code::

	X = tmech::trans(X);

reads entries that are already overwritten. It needs ``tmech::eval`` as well:

.. code::

	X = tmech::eval(tmech::trans(X));


Accessing elements
------------------

You can access the elements of any ``tensor_expression_wrapper`` with ``operator()``:

.. code::

    #include <tmech/tensor.h>

    tmech::tensor<double, 3, 2> A{1, 2, 3, 
                                  4, 5, 6
                                  7, 8, 9};
    auto fA = 2 * A;

    double d1 = A(0, 2);
    double d2 = fA(1, 2);
    
    tmech::tensor<double, 3, 3> B{11, 12, 13, 
                                  14, 15, 16,
                                  17, 18, 19,
                                  21, 22, 23, 
                                  24, 25, 26,
                                  27, 28, 29,
                                  31, 32, 33, 
                                  34, 35, 36,
                                  37, 38, 39};
                                     
    auto fB = 2 * B;

    double d1 = B(0, 2, 1);
    double d2 = fB(1, 2, 0);
    
    
The number of arguments to call ``operator()`` is always equal to the rank of the tensor.

Expression interface
--------------------

All ``tensor_base`` expressions in `tmech` provide the following interface:

Size
~~~~~

- ``dimension()`` returns the number of dimensions of the expression.
- ``rank()`` returns the rank of the expression.


Element access
~~~~~~~~~~~~~~

- ``operator()`` is an access operator. The number of arguments is always equal to the rank of the tensor expression.

