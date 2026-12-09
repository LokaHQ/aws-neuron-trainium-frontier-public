"""Embedded draft kernels; globals come from the selected standalone trainer."""
# ruff: noqa: F821

if _NKI_AVAILABLE:

    @nki.jit
    def fp8_wgrad_quantize(data, scales, scale_index: int):
        """Quantize once in HBM; use one current global scale per operand."""
        tokens, features = data.shape
        assert tokens % 256 == 0 and features % 512 == 0
        assert data.dtype == nl.bfloat16 and scales.shape == (6,)
        pid, programs = nl.program_id(axis=0), nl.num_programs(axes=0)
        assert programs == 2
        result = nl.ndarray(data.shape, dtype=nl.float8_e4m3, buffer=nl.shared_hbm)
        scale = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=scale, src=scales.ap(pattern=[[0, 128], [1, 1]], offset=scale_index))
        for token_tile in nl.static_range(tokens // programs // 128):
            start = pid * (tokens // programs) + token_tile * 128
            for feature_tile in nl.static_range(features // 512):
                column = feature_tile * 512
                values = nl.ndarray((128, 512), dtype=data.dtype, buffer=nl.sbuf)
                quantized = nl.ndarray((128, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                nisa.dma_copy(dst=values, src=data[start:start + 128, column:column + 512])
                # Explicit negative-zero bias preserves both zero signs in multiply/add.
                nisa.activation(dst=quantized, op=nl.copy, data=values, scale=scale, bias=-0.0)
                nisa.dma_copy(dst=result[start:start + 128, column:column + 512], src=quantized)
        # Storage reinterpretation only: native framework transports supported bytes.
        return result.view(nl.uint8)

    @nki.jit
    def fp8_wgrad_matmul(left, right, scales, product_index: int):
        """Compute left.T @ right using packed token contraction and FP32 sums."""
        tokens, rows = left.shape
        assert right.shape[0] == tokens and tokens % 256 == 0
        columns = right.shape[1]
        assert rows % 256 == 0 and columns % 512 == 0 and scales.shape == (6,)
        assert left.dtype == nl.uint8 and right.dtype == nl.uint8
        left = left.view(nl.float8_e4m3)
        right = right.view(nl.float8_e4m3)
        pid, programs = nl.program_id(axis=0), nl.num_programs(axes=0)
        assert programs == 2
        output = nl.ndarray((rows, columns), dtype=nl.float32, buffer=nl.shared_hbm)
        dequant = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dequant, src=scales.ap(pattern=[[0, 128], [1, 1]], offset=4 + product_index))
        for row_tile in nl.static_range(rows // programs // 128):
            row = pid * (rows // programs) + row_tile * 128
            for column_tile in nl.static_range(columns // 512):
                column = column_tile * 512
                accumulator = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for token_tile in nl.static_range(tokens // 256):
                    stationary = nl.ndarray((128, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    moving = nl.ndarray((128, 2, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    # Logical token = token_tile*256 + lane*128 + partition.
                    nisa.dma_copy(dst=stationary, src=left.ap(
                        pattern=[[rows, 128], [128 * rows, 2], [1, 128]],
                        offset=token_tile * 256 * rows + row))
                    nisa.dma_copy(dst=moving, src=right.ap(
                        pattern=[[columns, 128], [128 * columns, 2], [1, 512]],
                        offset=token_tile * 256 * columns + column))
                    nisa.nc_matmul(dst=accumulator, stationary=stationary, moving=moving,
                                   perf_mode=nisa.matmul_perf_mode.double_row,
                                   accumulate=token_tile > 0)
                rounded = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                result = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=rounded, op=nl.copy, data=accumulator, scale=dequant)
                nisa.tensor_copy(dst=result, src=rounded)
                nisa.dma_copy(dst=output[row:row + 128, column:column + 512], src=result)
        return output
