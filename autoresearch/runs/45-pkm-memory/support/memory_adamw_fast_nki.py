# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed in writing, software is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
# See the License for the specific language governing permissions and limitations.
"""Candidate full-bankfp32 AdamW with bounded dynamic iteration and full tensor outputs.

Uses the selected parent's Apache-licensed NKI Library Adam tile helper.
Prepared while probe1800-01 runs; no active source is changed.
"""
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def memory_adamw_fast(param, gradient, moment, square, step_size, inv_bias2_sqrt,
                      world: int):
    numel = param.shape[0] * param.shape[1]
    tile = 128 * 2048
    assert nl.num_programs(axes=0) == 2 and numel % (2 * tile) == 0
    half = numel // 2
    pid = nl.program_id(axis=0)
    pflat, gflat = param.reshape((numel,)), gradient.reshape((numel,))
    mflat, vflat = moment.reshape((numel,)), square.reshape((numel,))
    scale = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    bias = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    decay = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=scale, src=step_size.ap(pattern=[[0, 128], [0, 1]]))
    nisa.dma_copy(dst=bias, src=inv_bias2_sqrt.ap(pattern=[[0, 128], [0, 1]]))
    nisa.memset(dst=decay, value=1.0)
    for start in nl.dynamic_range(0, half, tile):
        pattern = [[2048, 128], [1, 2048]]
        p = nl.ndarray((128, 2048), dtype=nl.float32, buffer=nl.sbuf)
        g = nl.ndarray((128, 2048), dtype=nl.float32, buffer=nl.sbuf)
        m = nl.ndarray((128, 2048), dtype=nl.float32, buffer=nl.sbuf)
        v = nl.ndarray((128, 2048), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=p, src=pflat.ap(pattern=pattern, offset=pid * half,
                                        scalar_offset=start, indirect_dim=0))
        nisa.dma_copy(dst=g, src=gflat.ap(pattern=pattern, offset=pid * half,
                                        scalar_offset=start, indirect_dim=0))
        nisa.dma_copy(dst=m, src=mflat.ap(pattern=pattern, offset=pid * half,
                                        scalar_offset=start, indirect_dim=0))
        nisa.dma_copy(dst=v, src=vflat.ap(pattern=pattern, offset=pid * half,
                                        scalar_offset=start, indirect_dim=0))
        nisa.tensor_scalar(dst=g, data=g, op0=nl.multiply, operand0=1.0 / world)
        p, m, v, _ = _adam__adam_tile_compute(
            p, g, m, v, None, scale, bias, decay, .8, .995, 1e-10,
            1.0 - .8, 1.0 - .995, True, False)
        nisa.dma_copy(dst=pflat.ap(pattern=pattern, offset=pid * half,
                                  scalar_offset=start, indirect_dim=0), src=p)
        nisa.dma_copy(dst=mflat.ap(pattern=pattern, offset=pid * half,
                                  scalar_offset=start, indirect_dim=0), src=m)
        nisa.dma_copy(dst=vflat.ap(pattern=pattern, offset=pid * half,
                                  scalar_offset=start, indirect_dim=0), src=v)
    return param, moment, square
