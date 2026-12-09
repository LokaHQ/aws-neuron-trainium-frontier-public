# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed in writing, software is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
# See the License for the specific language governing permissions and limitations.
#
# Indirect scatter addressing follows the AWS NKI Library scatter_add pattern.
# Duplicate grouping, dummy destinations and bounded dynamic iteration are new.
"""Duplicate-safefp32 embedding gradients using public NKI0.5 DMA read-modify-write."""
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def memory_gradient_zero(like, rows: int):
    width = like.shape[1]
    assert width == 16 and rows % 256 == 0
    result = nl.ndarray((rows + 128, width), dtype=nl.float32, buffer=nl.shared_hbm)
    flat = result.reshape(((rows + 128) * width,))
    zero = nl.ndarray((128, 4096), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    flat_rows = rows * width // 4096
    for block in nl.static_range((flat_rows + 127) // 128):
        count = min(128, flat_rows - block * 128)
        nisa.dma_copy(dst=flat.ap(pattern=[[4096, count], [1, 4096]], offset=block * 128 * 4096),
                      src=zero[0:count, 0:4096])
    nisa.dma_copy(dst=result[rows:rows + 128, 0:width], src=zero[0:128, 0:width])
    return result


@nki.jit
def memory_gradient_scatter(gradient, index, source):
    """Merge repeated IDs within each128-request tile before unique-index DMA RMW.

    Each non-first duplicate gets a distinct dummy row and zero contribution.
    Duplicates across tiles accumulate through the serial dynamic loop's RMW.
    Only the first gradient.shape[0]-128 rows are the learned parameter gradient.
    """
    requests, full_width = source.shape
    assert nl.num_programs(axes=0) == 2 and full_width == 16
    width = full_width // 2
    column = nl.program_id(axis=0) * width
    rows = gradient.shape[0] - 128
    assert requests % 128 == 0 and index.shape == (requests,)
    for start in nl.dynamic_range(0, requests, 128):
        ids = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids, src=index.ap(pattern=[[1, 128], [0, 1]],
                                           scalar_offset=start, indirect_dim=0))
        ids_j = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids_j, src=index.ap(pattern=[[0, 128], [1, 128]],
                                             scalar_offset=start, indirect_dim=0))
        ids_float = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ids_float, src=ids)
        matches = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=matches, data=ids_j, op0=nl.equal, operand0=ids_float)
        previous = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(dst=previous, pattern=[[-1, 128]], channel_multiplier=1,
                           on_true_tile=matches, on_false_value=0.0, cmp_op=nl.greater_equal, offset=-1)
        previous_count = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=previous_count, op=nl.add, data=previous, axis=1)
        first = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=first, data=previous_count, op0=nl.equal, operand0=0.0)

        # Broadcast source requests through HBM stride0; accumulate on VectorE infp32.
        repeated = nl.ndarray((128, width, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=repeated, src=source.ap(pattern=[[0, 128], [1, width], [full_width, 128]], offset=column,
                                                  scalar_offset=start, indirect_dim=0))
        weighted = nl.ndarray((128, width, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=weighted, data1=repeated,
                           data2=matches.ap(pattern=[[128, 128], [0, width], [1, 128]]), op=nl.multiply)
        grouped = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=grouped, op=nl.add, data=weighted, axis=2)
        unique_values = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=unique_values, data=grouped, op0=nl.multiply, operand0=first)

        real_ids = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=real_ids, data=ids, op0=nl.multiply, operand0=first)
        dummy_ids = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=dummy_ids, pattern=[[0, 1]], offset=rows, channel_multiplier=1)
        not_first = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=not_first, data=first, op0=nl.multiply, operand0=-1.0,
                           op1=nl.add, operand1=1.0)
        masked_dummy = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=masked_dummy, data=dummy_ids, op0=nl.multiply, operand0=not_first)
        unique_ids = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=unique_ids, data1=real_ids, data2=masked_dummy, op=nl.add)
        destination = gradient.ap(pattern=[[full_width, 128], [1, width]], offset=column, vector_offset=unique_ids, indirect_dim=0)
        nisa.dma_compute(dst=destination, srcs=[destination, unique_values], reduce_op=nl.add, unique_indices=True)
    return gradient
