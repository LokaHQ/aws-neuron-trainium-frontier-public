#!/usr/bin/env python3
"""(150 speed2) R150_H2D_CODES on top of patch_xfer's output (fm3 6a182aee + patch_live + patch_xfer = 095fe0c0).

The hm8 gather produces bf16(e4m3(clamp(q * s * 2**-E)) * 2**E): every value is an e4m3fn code times 2**E. With
R150_H2D_CODES=1 the gather writes the one-byte codes instead (native gather_e4m3_codes: the same row arithmetic, then the
bf16 bits through a 65536-entry bf16 -> code table), the H2D moves 16 MiB of codes instead of 32 MiB of bf16 (the FP8
profile: the 32 MiB H2D takes 19.3 ms at the update tail, bandwidth-bound under 64-rank contention), and the device
decodes them with fp8h's table (hostmem_fp8_decode: value of every code times 2**E, exact in bf16) into the same leaf.
Bitwise the same leaf values (CPU test: codes -> decode == the bf16 gather for every row; training losses and tables).
Only for the int8 tables without count / OM heads (refuses otherwise). Usage: patch_codes.py BASE OUT
"""
import hashlib, sys
from pathlib import Path

base, out = Path(sys.argv[1]), Path(sys.argv[2])
s = base.read_text()
BASES = ("095fe0c0",)
h = hashlib.sha256(s.encode()).hexdigest()
assert h[:8] in BASES or "--any" in sys.argv, f"base {h[:8]} not in {BASES}"


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:80]!r}")
    s = s.replace(old, new)


sub('D2H_TEMP150 = os.environ.get("R150_D2H_TEMP", "0") == "1"   # (150 speed2) push D2H into fresh CPU tensors\n',
    'D2H_TEMP150 = os.environ.get("R150_D2H_TEMP", "0") == "1"   # (150 speed2) push D2H into fresh CPU tensors\n'
    'H2D_CODES150 = os.environ.get("R150_H2D_CODES", "0") == "1"   # (150 speed2) hm8 rows to the device as e4m3 codes\n')

# native: codes gather
sub('''// The portable loop of gather_e4m3 (tests compare it with the AVX-512 path).
''', '''// (150 speed2) R150_H2D_CODES: gather_e4m3's rows as one-byte e4m3fn codes: the same bf16 values, mapped through lut16
// (bf16 bits -> code byte of value * 2**-E, exact for every value the gather produces).
void gather_e4m3_codes(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor lut16, torch::Tensor out,
                       double inv, double scale) {
  const int64_t n = keys.size(0), d = wq.size(1);
  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();
  const uint8_t* L = lut16.data_ptr<uint8_t>(); uint8_t* O = out.data_ptr<uint8_t>();
  const float fi = (float)inv, fs = (float)scale;
  std::vector<uint16_t> tmp(d);
  for (int64_t i = 0; i < n; ++i) {
    if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }
    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; uint8_t* o = O + i * d;
#ifdef HM8_AVX
    if (d == 64) {
      hm8_row_e4m3_avx(q, s, fi, fs, tmp.data());
      for (int64_t j = 0; j < d; ++j) o[j] = L[tmp[j]];
      continue;
    }
#endif
    for (int64_t j = 0; j < d; ++j) {
      const at::BFloat16 v = (at::BFloat16)(hm8_e4m3_round(hm8_clamp240(((float)q[j] * s) * fi)) * fs);
      o[j] = L[v.x];
    }
  }
}

// The portable loop of gather_e4m3 (tests compare it with the AVX-512 path).
''')
sub('  m.def("gather_e4m3_scalar", &gather_e4m3_scalar, py::call_guard<py::gil_scoped_release>());\n',
    '  m.def("gather_e4m3_scalar", &gather_e4m3_scalar, py::call_guard<py::gil_scoped_release>());\n'
    '  m.def("gather_e4m3_codes", &gather_e4m3_codes, py::call_guard<py::gil_scoped_release>());\n')

# init: buffers
sub('''        # Two device leaves by batch parity, like 42's input buffer sets: the publish of batch j fills mem[j % 2],
''', '''        self._codes150 = None   # (150 speed2) R150_H2D_CODES: [2] host code rows, [2] device codes, decode table
        if H2D_CODES150:
            if not self.int8 or self.count_heads or self.n_om or self.fp8_h2d:
                raise ValueError("(150) R150_H2D_CODES needs the hm8 int8 tables without count / OM heads (and no FP8_H2D)")
            pin = self._host_pin is not None and torch.device(device).type == "neuron"
            self._codes150 = [torch.zeros((e_, d_), dtype=torch.uint8, pin_memory=pin) for _ in range(2)]
            self._codes_dev150 = [torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.uint8, device=device)
                                  for _ in range(2)]
            self._lut_dev150 = hostmem_fp8_lut(self.fp8_exp).to(device)
            b = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(torch.float32)
            self._lut16_150 = (b * (2.0 ** -self.fp8_exp)).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
            print0(f"(150) R150_H2D_CODES: hm8 rows go to the device as e4m3 codes ({e_ * d_ / 2 ** 20:.1f} MiB per batch, "
                   f"pinned {pin}), decoded on the device by the fp8h table (x 2**{self.fp8_exp})")
        # Two device leaves by batch parity, like 42's input buffer sets: the publish of batch j fills mem[j % 2],
''')

# gather: codes instead of bf16 rows
sub('''            self.native.gather_e4m3(keys, self._wq, self._ws, self._host_rows, 2.0 ** -self.fp8_exp, 2.0 ** self.fp8_exp)
''', '''            if self._codes150 is not None:   # (150 speed2) R150_H2D_CODES: the same values as one-byte codes
                self.native.gather_e4m3_codes(keys, self._wq, self._ws, self._lut16_150, self._codes150[j % 2],
                                              2.0 ** -self.fp8_exp, 2.0 ** self.fp8_exp)
            else:
                self.native.gather_e4m3(keys, self._wq, self._ws, self._host_rows, 2.0 ** -self.fp8_exp, 2.0 ** self.fp8_exp)
''')
sub('''            if self.fp8_h2d:   # (fp8h) uint8 codes to the device, decoded into the leaf by the same table
''', '''            if self._codes150 is not None:   # (150 speed2) R150_H2D_CODES: codes to the device, decoded into the leaf
                codes_dev = self._codes_dev150[j % 2]
                if H2D_CHUNKS150 > 1:
                    _h2d150(codes_dev, self._codes150[j % 2].view(codes_dev.shape), SPD2_H2D_NB)
                else:
                    codes_dev.copy_(self._codes150[j % 2].view(codes_dev.shape), non_blocking=SPD2_H2D_NB)
                fn = (_compiled("fp8h_decode", hostmem_fp8_decode) if codes_dev.device.type == "neuron"
                      else hostmem_fp8_decode)
                self.mem.copy_(fn(codes_dev, self._lut_dev150))
            elif self.fp8_h2d:   # (fp8h) uint8 codes to the device, decoded into the leaf by the same table
''')
out.write_text(s)
print(out, hashlib.sha256(s.encode()).hexdigest())
