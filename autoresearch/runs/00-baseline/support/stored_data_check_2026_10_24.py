"""Non-parameter bytes of a final.pt from its zip index and pickle alone. Read-only, standard library only: no torch, no
tensor data read, so it can run beside device jobs.

torch.save writes a zip whose data.pkl describes every tensor (storage key, dtype, shape, offset) and whose data/<key>
entries hold the storages. data.pkl is parsed with a restricted unpickler that allows only OrderedDict, the tensor-rebuild
call and the typed-storage names. Following prepare.checkpoint_size_report, every byte of the file that is not a trained
parameter counts against the 1 GiB allowance: persistent buffers, metadata and serialization overhead. The persistent
buffers of the runs 92-98 source family are the output-memory tags (`om_tags.<k>.tags`), compact count tables
(`*.table`) and canonical token ids (`hostmem_canon_ids`); every other model_state entry there is an nn.Parameter of
the scoring model (host rows are nn.Embedding weights). Shared or partial storages are reported, since they would change
the count. Tensors of the dtypes torch.save writes as an untyped storage plus a dtype (torch.storage._new_dtypes, e.g. the
float8_e4m3fn host tables of run 99's TABLE_SAVE_FP8) are read through `_rebuild_tensor_v3`.
Usage: stored_data_check_2026_10_24.py CHECKPOINT OUT.json
"""
import collections
import json
import math
import os
import pickle
import re
import sys
import zipfile

ALLOWANCE = 1 << 30
BUFFER_NAMES = re.compile(r"(^|\.)(tags|table)$|^hostmem_canon_ids$")
ELSIZE = {"BFloat16Storage": 2, "HalfStorage": 2, "FloatStorage": 4, "DoubleStorage": 8, "LongStorage": 8,
          "IntStorage": 4, "ShortStorage": 2, "CharStorage": 1, "ByteStorage": 1, "BoolStorage": 1, "UntypedStorage": 1}
NEW_DTYPES = {"float8_e5m2": 1, "float8_e4m3fn": 1, "float8_e5m2fnuz": 1, "float8_e4m3fnuz": 1, "float8_e8m0fnu": 1,
              "float4_e2m1fn_x2": 1, "bits8": 1, "bits16": 2, "bits1x8": 1, "bits2x4": 1, "bits4x2": 1, "complex32": 4,
              "uint16": 2, "uint32": 4, "uint64": 8}


class StorageType:
    def __init__(self, name):
        self.name = name


class Storage:
    def __init__(self, stype, key, numel):
        self.stype, self.key, self.numel = stype, key, numel


class TensorRef:
    def __init__(self, storage, offset, size, dtype, elsize):
        self.storage, self.offset, self.size, self.dtype, self.elsize = storage, offset, tuple(size), dtype, elsize


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
    return TensorRef(storage, storage_offset, size, storage.stype[:-len("Storage")], ELSIZE[storage.stype])


def _rebuild_tensor_v3(storage, storage_offset, size, stride, requires_grad, backward_hooks, dtype, metadata=None):
    return TensorRef(storage, storage_offset, size, dtype.name, NEW_DTYPES[dtype.name])


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if (module, name) == ("torch._utils", "_rebuild_tensor_v3"):
            return _rebuild_tensor_v3
        if (module == "torch" and (name in ELSIZE or name in NEW_DTYPES)
                or (module, name) == ("torch.storage", "UntypedStorage")):
            return StorageType(name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")

    def persistent_load(self, pid):
        kind, stype, key, _location, numel = pid
        assert kind == "storage", pid
        return Storage(stype.name, key, numel)


def main():
    path, out_path = sys.argv[1], sys.argv[2]
    zf = zipfile.ZipFile(path)
    root = zf.infolist()[0].filename.split("/")[0]
    entry_bytes = {i.filename.split("/")[-1]: i.file_size for i in zf.infolist() if f"{root}/data/" in i.filename}
    payload = Restricted(zf.open(f"{root}/data.pkl")).load()
    file_bytes = os.path.getsize(path)
    tensors, users = [], collections.Counter()
    for name, t in payload["model_state"].items():
        nbytes = math.prod(t.size) * t.elsize
        users[t.storage.key] += 1
        tensors.append({"name": name, "dtype": t.dtype, "shape": list(t.size), "nbytes": nbytes,
                        "storage": t.storage.key, "storage_bytes": t.storage.numel * ELSIZE[t.storage.stype],
                        "offset": t.offset,
                        "buffer": bool(BUFFER_NAMES.search(name))})
    irregular = [t["name"] for t in tensors if users[t["storage"]] > 1 or t["offset"] or t["nbytes"] != t["storage_bytes"]
                 or t["storage_bytes"] != entry_bytes[t["storage"]]]
    parameter_bytes = sum(t["nbytes"] for t in tensors if not t["buffer"])
    buffers = {t["name"]: t["nbytes"] for t in tensors if t["buffer"]}
    non_parameter = file_bytes - parameter_bytes
    res = {"checkpoint": path, "file_bytes": file_bytes, "payload_keys": list(payload), "tensors": len(tensors),
           "storages": len(entry_bytes), "irregular_storages": irregular, "parameter_bytes": parameter_bytes,
           "buffer_bytes": sum(buffers.values()), "buffers": buffers,
           "other_bytes": non_parameter - sum(buffers.values()), "non_parameter_bytes": non_parameter,
           "allowance_bytes": ALLOWANCE, "headroom_bytes": ALLOWANCE - non_parameter, "fits": non_parameter <= ALLOWANCE,
           "meta": payload.get("meta")}
    print(json.dumps({k: v for k, v in res.items() if k not in ("buffers", "meta")}, indent=1))
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
        fh.write("\n")


if __name__ == "__main__":
    main()
