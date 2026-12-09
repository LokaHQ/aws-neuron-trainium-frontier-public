# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed in writing, software is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
# See the License for the specific language governing permissions and limitations.
"""Candidate duplicate-safe scatter: one-zero TensorE reduction and loop unrolling.

Prepared while probe1800-01 runs; this file is not embedded in its source.
"""
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def memory_gradient_scatter_fast(gradient, index, source, unroll: int = 8):
    requests, full_width = source.shape
    assert nl.num_programs(axes=0) == 2 and full_width == 16
    width = full_width // 2
    column = nl.program_id(axis=0) * width
    rows = gradient.shape[0] - 128
    count = min(unroll, requests // 128)
    assert requests % (128 * count) == 0 and index.shape == (requests,)
    for block in nl.dynamic_range(0, requests, 128 * count):
        for inner in nl.static_range(count):
            start = block + inner * 128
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
                               on_true_tile=matches, on_false_value=0.0,
                               cmp_op=nl.greater_equal, offset=-1)
            previous_count = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=previous_count, op=nl.add, data=previous, axis=1)
            first = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=first, data=previous_count, op0=nl.equal, operand0=0.0)

            # Equality is symmetric: matches.T @ source groups equal source IDs.
            # Load each source row once, instead of replicating it128 times through HBM.
            values = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=values, src=source.ap(pattern=[[full_width, 128], [1, width]],
                                                   offset=column, scalar_offset=start, indirect_dim=0))
            grouped_ps = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=grouped_ps, stationary=matches, moving=values,
                           is_stationary_onezero=True, accumulate=False)
            grouped = nl.ndarray((128, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=grouped, src=grouped_ps)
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
            destination = gradient.ap(pattern=[[full_width, 128], [1, width]], offset=column,
                                       vector_offset=unique_ids, indirect_dim=0)
            nisa.dma_compute(dst=destination, srcs=[destination, unique_values],
                             reduce_op=nl.add, unique_indices=True)
    return gradient
