/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef TENSOR_RAW_IO_H
#define TENSOR_RAW_IO_H

// Included by tmech.h inside namespace tmech.

/**
 * Writes the sizeof(T)*size() bytes of the entries, in raw_data() order. The
 * format is host-native: no endianness, shape or version information.
 * @throws std::runtime_error if the stream fails.
*/
template<typename T, std::size_t Dim, std::size_t Rank, std::enable_if_t<std::is_trivially_copyable_v<T>>* = nullptr>
inline void write_raw(std::ostream& os, tensor<T, Dim, Rank> const& value){
    if(!os.write(reinterpret_cast<char const*>(value.raw_data()), static_cast<std::streamsize>(sizeof(T) * value.size()))){
        throw std::runtime_error("tmech::write_raw: stream write failed");
    }
}

/**
 * Reads what write_raw wrote into a tensor of the same type.
 * @throws std::runtime_error if the stream fails or ends early; value is then
 * unspecified.
*/
template<typename T, std::size_t Dim, std::size_t Rank, std::enable_if_t<std::is_trivially_copyable_v<T>>* = nullptr>
inline void read_raw(std::istream& is, tensor<T, Dim, Rank>& value){
    if(!is.read(reinterpret_cast<char*>(value.raw_data()), static_cast<std::streamsize>(sizeof(T) * value.size()))){
        throw std::runtime_error("tmech::read_raw: stream read failed or truncated");
    }
}

// Checkpoint hooks of the numsim-core history_property protocol, found by ADL:
// old value first, then new. The protocol requires the void return type.
template<typename T, std::size_t Dim, std::size_t Rank, std::enable_if_t<std::is_trivially_copyable_v<T>>* = nullptr>
inline void numsim_serialize(std::ostream& os, tensor<T, Dim, Rank> const& old_v, tensor<T, Dim, Rank> const& new_v){
    write_raw(os, old_v);
    write_raw(os, new_v);
}

template<typename T, std::size_t Dim, std::size_t Rank, std::enable_if_t<std::is_trivially_copyable_v<T>>* = nullptr>
inline void numsim_deserialize(std::istream& is, tensor<T, Dim, Rank>& old_v, tensor<T, Dim, Rank>& new_v){
    read_raw(is, old_v);
    read_raw(is, new_v);
}

#endif // TENSOR_RAW_IO_H
