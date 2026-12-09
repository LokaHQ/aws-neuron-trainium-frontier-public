# Writing the 210.7 GB checkpoint inside the official budget (web + torch 2.11 source review, ~)

Research agent (Opus 5.5, session b5375bf8), after AWS reported that f5 (`sub-3cabeb85`) was stopped at the 14,400 s
charged budget before `final.pt` was written. No benchmarks were run (a device check held the device); no files changed.

## Recommendation, best first

1. **Freeze the host tables near the end and stream their records into `final.pt.partial` from a background thread,
   with torch's own writer.**
   - Put the 16 `hostmem.*.weight` tables first in `model_state`.
   - `w = torch._C.PyTorchFileWriter(partial, torch.serialization.get_crc32_options(),
     torch.serialization._get_storage_alignment())`, the arguments `torch.save` uses (`serialization.py:830`).
   - Background thread: `w.write_record(f"data/{i}", t.untyped_storage(), nbytes)` for i = 0..15. The Storage overload
     releases the GIL (`init.cpp`).
   - At the end, join the thread, then `torch.serialization._save(obj, proxy, pickle, 2, False)` and
     `w.write_end_of_file()`.
   - The proxy skips the records already written. It asserts the same `data_ptr` and nbytes, and falls back to a full
     save if they differ. It holds back the small records (`data.pkl`, `.format_version`, `.storage_alignment`,
     `byteorder`) until after all `data/*` records.
   - **Timing on a 0.5 GB/s disk:** ~412 s of streaming (freeze ~500-550 s before the end), then ~9 s for the 4.5 GB tail
     and finalize. The training lost to the reserve drops from ~670 s to ~30-60 s.
   - **Cost:** the tables are frozen for the last ~8 minutes. This is nearly free if the tables' LR warmdown reaches ~0
     at the freeze.
   - **Complexity:** ~100-150 lines, using the private `_save` (acceptable with torch 2.11 pinned).
   - **Progress check:** call `os.fdatasync` on a second read-only fd of the same file after each table. This measures
     the true disk rate.
2. **Only if the CPU is the limit:** `torch.serialization.skip_data()` (`serialization.py:385`) writes a skeleton with
   holes; read the offsets back with `PyTorchFileReader.get_record_offset`, then fill them with threaded `os.pwrite`.
   - On EBS this is no faster, because the per-volume cap applies (gp3 is 125 MiB/s baseline, up to 2,000 MiB/s; the
     instance's EBS limit is 80 Gbps).
   - The CRCs end up wrong: torch tolerates that, but `zipfile.testzip` would fail.
3. `torch.serialization.set_crc32_options(False)` saves CPU time only.
4. **Not recommended:**
   - deltas written in place: scattered rows cost IOPS on EBS, and the CRCs go stale;
   - zlib: saves ~16% (~58 s) but breaks raw mmap loading;
   - a 4-bit dtype: changes the model.

## Format facts (torch 2.11)

- **Storage keys:** `storage_key = id_map.setdefault(storage._cdata, str(len(id_map)))` (`serialization.py:1235`), in
  pickling order. Then `data.pkl` (1260), `.format_version` (1266), `.storage_alignment` (1268), `byteorder` (1277), and
  the storages (1280-1313).
- **Record order does not matter for loading:** the default and mmap loads look each record up by name through the zip
  central directory (2083).
- **Pitfall:** `_get_offset` (~2010-2058) asserts the first key is `'0'` and that storages are contiguous in key order. It is used for `map_location='meta'`, FakeTensor loads and `calculate_storage_offsets=True`, and an organizer size tool
  could load with meta. So write `data/0..N` in key order, contiguously, with the small records after them.
- Writing a record name twice raises an assertion. Zip64 is already handled. Keep the default alignment of 64.

## Other stacks

- PyTorch DCP `async_save`: a sharded directory (`dcp_to_torch_save` converts it, at the cost of a second full write).
- Megatron/NeMo async: needs the DCP `torch_dist` format.
- NxD `async_save`: per-tag directories.
- torchsnapshot: a directory, and not installed here.
- CheckFreq: snapshot, then background persist, the same pattern as option 1.
- Gemini: checkpoints held in CPU memory.

None of these produces a single `torch.load`-able file.

## Disk and "written"

- **Hardware:** trn2.48xlarge has 4 x 1.92 TB of instance-store NVMe and 80 Gbps of EBS bandwidth.
- **EBS:** the cap is per volume (I/Os are counted at up to 256 KiB, sequential ones merged), so extra writers do not
  beat it.
- **Our local 1.5 GB/s is probably a single-thread copy + CRC limit.** With `dirty_ratio`=20, `dirty_background_ratio`=10
  and ~1.15 TB available, most of the file lands in page cache.
- **The official ~0.57 GB/s fits a mix:** page-cache speed until the dirty limit (or a container memory limit), then disk
  speed. The device itself may therefore be slower than 0.57 GB/s; section 22's fsync'd probe measures the device, which
  is the conservative choice.
- **"Written" most likely means the file exists at the stop:** `torch.save` never fsyncs, and the 73 GB upload succeeded
  without one. Fsync the tail if time allows, or rename first and fsync afterwards.

## Sources

- https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html
- https://pytorch.org/docs/stable/_modules/torch/distributed/checkpoint/format_utils.html
- https://docs.nvidia.com/megatron-core/developer-guide/0.17.1/apidocs/core/core.dist_checkpointing.strategies.async_utils.html
- https://docs.nvidia.com/nemo/megatron-bridge/0.6.0/training/checkpointing.html
- https://awsdocs-neuron.readthedocs-hosted.com/en/v2.32.0/_sources/libraries/neuronx-distributed/save_load_developer_guide.rst
- https://arxiv.org/html/2406.13768v1 (FastPersist)
- https://par.nsf.gov/biblio/10286595-checkfreq-frequent-fine-grained-dnn-checkpointing
- https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints
- https://www.github.com/pytorch/torchsnapshot
- https://raw.githubusercontent.com/pytorch/pytorch/v2.11.0/torch/csrc/jit/python/init.cpp
- https://raw.githubusercontent.com/pytorch/pytorch/v2.11.0/caffe2/serialize/inline_container.cc
- https://aws.amazon.com/ec2/instance-types/trn2/
- https://docs.aws.amazon.com/ebs/latest/userguide/general-purpose.html
- https://docs.aws.amazon.com/ebs/latest/userguide/ebs-io-characteristics.html
- https://docs.kernel.org/admin-guide/sysctl/vm.html
- https://man7.org/linux/man-pages/man2/sync_file_range.2.html
- local: /home/ubuntu/workspace/native_venv/lib/python3.12/site-packages/torch/serialization.py
