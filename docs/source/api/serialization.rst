Binary I/O and checkpoints
==========================

``tmech::write_raw`` and ``tmech::read_raw`` write and read the entries of a
``tensor`` as raw bytes, in ``raw_data()`` order. They need a trivially
copyable value type and throw ``std::runtime_error`` if the stream fails.

.. code-block:: cpp

   tmech::tensor<double, 3, 2> A, B;
   std::stringstream stream;
   tmech::write_raw(stream, A);
   tmech::read_raw(stream, B);

The stream holds ``sizeof(T) * size()`` bytes per tensor. The format is
host-native: it has no endianness, shape or version information, so read it
back into the same tensor type on a compatible build. Open file streams with
``std::ios::binary``.

Checkpoint hooks
----------------

``numsim_serialize(os, old_v, new_v)`` and
``numsim_deserialize(is, old_v, new_v)`` write and read two tensors, old then
new. They are the customization point of numsim-core's ``history_property``,
which finds them by argument-dependent lookup. tmech does not depend on
numsim-core. The macro ``TMECH_HAS_NUMSIM_HOOKS`` is defined if the hooks are
available.
