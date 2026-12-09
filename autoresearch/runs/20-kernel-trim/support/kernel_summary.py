import json
import sys
d = json.load(open(sys.argv[1]))
v = next(iter(d.values()))
ms = lambda k: round(v.get(k, 0) * 1e3, 2)
print(json.dumps({"total_ms": ms("total_time"), "pe_ms": ms("tensor_engine_active_time"), "act_ms": ms("scalar_engine_active_time"),
  "dve_ms": ms("vector_engine_active_time"), "pool_ms": ms("gpsimd_engine_active_time"), "dma_ms": ms("dma_active_time"),
  "hwdge_ms": ms("hardware_dynamic_dma_active_time"), "swdge_ms": ms("software_dynamic_dma_active_time"), "sync_ms": ms("sync_engine_active_time")}))
