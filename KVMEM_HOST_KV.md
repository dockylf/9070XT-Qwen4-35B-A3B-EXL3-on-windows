# KVMem-style host KV tier (`--kvmem`)

Borrows the core KVMem idea — keep the **full native KV history in host RAM**,
keep only what a step actually reads on the GPU — and applies it to Qwen4-HIP's
sparse attention:

- Qwen4's 10 full-attention layers use QSA: per token the indexer selects the
  top-512 compressed blocks (4 tokens each = 2048 tokens, ≤128 of the 16-token
  KV pages). Everything else is never touched during that step.
- So the INT4 KV page arrays do not need to live in VRAM at all. `--kvmem`
  allocates them in **pinned host memory** (`hipHostMalloc`, device-accessible
  zero-copy on HIP) and the sparse attention reads the selected blocks over
  PCIe directly. The GPU still keeps the stuff it scans in full every step:
  QSA indexer caches, DeltaNet/PLE recurrent states, the page table, scratch.

This is the zero-copy cut of the idea (no explicit VRAM block pool / staged
working set yet) — it needs only a handful of allocation changes.

## Changes

- `Qwen4ModelConfig::kvmem_host_kv` (`src/model/qwen4_model.hpp`)
- `Qwen4DecodeEngine::allocate_runtime_buffers()` (`src/model/qwen4_model.cpp`):
  `d_k_pages_` / `d_v_pages_` (10 full-attention layers) and
  `d_mtp_k_pages_` / `d_mtp_v_pages_` (MTP layer) are allocated via
  `hipHostMalloc` when enabled; tracked in `owned_host_ptrs_` and freed with
  `hipHostFree` in `free_all()`. Indexer caches stay in VRAM.
- `qwen4_server --kvmem` (or env `QWEN4_KVMEM=1`).

## Measured (RX 9070 XT 16 GB, 2.5 bpw 16GB checkpoint, 320K ctx, `--no-vision`)

| | baseline | `--kvmem` | delta |
| --- | ---: | ---: | ---: |
| free VRAM after load | 1.58 GiB | **3.51 GiB** | **+1.93 GiB** |
| M=1 decode (`--benchmark`) | 6.44 ms/tok (155.3 tok/s) | 6.82 ms/tok (146.7 tok/s) | +5.9% time |
| MTP draft | 0.32 ms | 0.36 ms | +12% |
| M=4 verify | 0.79 ms | 0.83 ms | +5% |
| effective @80% accept | 1677.7 tok/s | 1557.0 tok/s | −7.2% |
| `--eval` live decode (5 tasks) | 350.1 tok/s | 363.0 tok/s | flat (short ctx) |
| greedy 60-token output | identical | identical | bit-exact ✓ |

Host RAM price: **1980 MiB pinned** at 320K (scales linearly, ~6.3 GiB at 1M).

With +1.93 GiB of VRAM freed, the **3.0 bpw checkpoint (13.90 GiB weights,
+1.87 GiB vs 2.5 bpw) now fits at full 320K context** on the 16 GB card.

Measured on the 3.0 bpw checkpoint (`--ctx 327680 --kvmem --kv-int8`,
`--no-vision`): free VRAM after load 1.64 GiB, pinned host KV 3960 MiB,
`--eval --effort high` 5 tasks / 604 tok = **333.2 tok/s** decode, spec
accept 78.8%, all answers correct; 2045-token prompt prefill TTFT 673 ms.

## Limits / not done yet

- Zero-copy reads inside the attention kernel (PCIe), not an explicit
  VRAM block pool with spill/recall staging. No sink/recent pinning, no
  generation ring — everything is reachable in host RAM by construction.
- Pinned host KV is big: ~2 GiB @ 320K, ~6.3 GiB @ 1M. No SSD tier.
- `--continuous-batch` with `--kvmem` untested.

## INT8 KV option (`--kv-int8`)

The QSA KV groups are 32-element groups; `--kv-int8` (or `QWEN4_KV_INT8=1`)
switches the group storage type at runtime:

| | Int4Group32 (default) | Int8Group32 (`--kv-int8`) |
| --- | --- | --- |
| bytes / 32 elems | 18 B (`u16 scale` + 16 nibbles, bias +8) | 36 B (`u16 scale` + `u16 pad` + 32× int8) |
| bytes / 256-dim head | 144 B | 288 B (16 B aligned) |
| quant | `scale = max_abs/7`, `[-7..7]+8` | `scale = max_abs/127`, `[-127..127]` |
| dequant | fp16 mantissa trick | `unpack_i8` (fp16 mantissa trick), scaled |

Implementation: the 6 KV-touching kernels are templated on the group type
(`kv_cache_append`, `prep_qkv_append_fused`, `gqa8` sparse decode, generic
sparse split, `wmma` prefill, `gqa8` prefill); the C++ wrappers take `void*`
KV page pointers + `bool kv_i8` and dispatch `Int4Group32` / `Int8Group32`.
The indexer caches stay `Int8Vec128` (already FP8-ish) and are untouched.

Cost (9070 XT 16 GB, 2.5 bpw, 320K ctx, `--no-vision`):

| | int4 | int4 `--kvmem` | int8 `--kvmem` |
| --- | ---: | ---: | ---: |
| M=1 decode (`--benchmark`) | 6.44 ms (155.3 tok/s) | 6.82 ms (146.7) | 7.19 ms (139.1) |
| effective @80% accept | 1677.7 tok/s | 1557.0 tok/s | 1416.0 tok/s |
| `--eval` live decode (5 tasks) | 350.1 tok/s | 363.0 tok/s | 363.8 tok/s |
| host KV (pinned) | — | 1980 MiB | 3960 MiB |
| free VRAM after load | 1.58 GiB | 3.51 GiB | 3.51 GiB |

## Prefill throughput with host KV (measured)

Cold prefill on the 3.0 bpw checkpoint (`--no-vision`, one request, graph
warm, `prefill_tok_s` = prefilled tokens / prefill-only ms):

| KV placement | 5.5k-token prompt | 19.5k-token prompt |
| --- | ---: | ---: |
| VRAM int4 KV (`--ctx 65536`) | 7826 tok/s | 6715 tok/s |
| VRAM int8 KV (`--ctx 65536 --kv-int8`) | 7852 tok/s | 6793 tok/s |
| host int4 KV (`--ctx 1048576 --kvmem`) | 7815 tok/s | 6636 tok/s |
| host int8 KV (`--ctx 1048576 --kvmem --kv-int8`) | 7833 tok/s | 6693 tok/s |

(Re-measured after the int8-WMMA prefill work; the earlier host-KV penalty is
gone because selected KV blocks are staged into the VRAM pool and QKV append
writes are coalesced 16-byte bursts.)

Prefill now runs the hot matmuls on the RDNA4 int8 WMMA path (`v_wmma_i32_
16x16x16_iu8`, ~3x the fp16 WMMA rate):
- Dense EXL3 projections + shared expert: trellis weights are decoded once per
  call to a fragment-order int8 plane (`src/kernels/exl3_wmma_i8.hip`),
  activations quantized per row; 128x128 tile.
- MoE routed experts: gate/up and down experts run a grouped int8 GEMM over
  per-expert sorted rows (`moe_grouped_i8_kernel`); the int8 quantization is
  fused into the gather+WHT and SiLU+WHT producers (no fp16 round-trip).
- Hyper-connections: down/up projections also run int8 WMMA with the fused
  sigmoid gate + gated stream mix (`hc_up_mix_i8_wmma_kernel`); the per-2048
  group quantization is fused into the grouped RMSNorm+inject kernel and the
  quantized normed vector feeds both the down GEMM and the gated mix.
- QKV preparation: warp-per-head kernel with a precomputed per-token mRoPE
  cos/sin table and LDS-staged coalesced 16-byte KV page writes.
- Long-context sparse attention: per-16-query-tile union of the indexer-selected
  4-token blocks runs the dense 16x16 WMMA kernel over the union with per-query
  masks (`QWEN4_SPARSE_UNION=0` disables; unions above u_cap=1536 fall back to
  the per-query scalar kernel).

Set `QWEN4_I8_GEMM=0`, `QWEN4_MOE_I8=0` or `QWEN4_HC_I8=0` to fall back to the
fp16 WMMA paths for the dense / MoE / HC pieces respectively. QSA sparse
attention still dominates long-context chunks; the scalar fallback kernel
(used when a 16-query tile's union exceeds the cap) is issue-bound and is the
next target.

`--eval` 5/5 correct with int8 KV; default int4 path unchanged (regression
check 6.46 ms). INT8 doubles KV bytes: without `--kvmem` it fits only to
~170K ctx in 16 GB VRAM — use `--kvmem` for 320K/1M.
