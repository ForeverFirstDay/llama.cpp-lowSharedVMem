# Ornith-1.5-9B (qwen35) backport

This branch adds Qwen3.5 architecture support on top of llama.cpp commit `9b17d74a` (2025-11-14) to run `ornith-ai/Ornith-1.5-9B-GGUF`.

## Target model

- Model: `Ornith-1.5-9B-Q8_0.gguf`
- GGUF `general.architecture = qwen35`
- 32 trunk layers + 1 MTP layer (`nextn_predict_layers = 1`)
- Linear attention layers use gated delta net, with a full attention layer every 4 layers

## Changed files

- `src/models/qwen35.cpp`: new Qwen3.5 graph
- `src/models/models.h`: `llm_build_qwen35`
- `src/llama-arch.h` / `src/llama-arch.cpp`: `LLM_ARCH_QWEN35`, `full_attention_interval`, `ssm_a` / `ssm_beta` / `ssm_alpha` tensors
- `src/llama-model.h` / `src/llama-model.cpp`: hparams, tensor loading, graph dispatch, RoPE type; the MTP layer is loaded but skipped
- `src/llama-vocab.h` / `src/llama-vocab.cpp`: `qwen35` pre-tokenizer
- `src/llama-context.cpp`: qwen35 graph node limit; forces `n_ubatch = 1`
- `src/CMakeLists.txt`: adds `models/qwen35.cpp`

## Key decisions

1. **The Vulkan backend is unchanged**: `ggml/src/ggml-vulkan` is not modified; the model uses only ggml ops available in this version.
2. **Only the autoregressive gated delta net path is kept.** The upstream chunked graph is numerically incorrect with this ggml version: natural-text PPL around 21.7 and around 662 for a single chunk, while the autoregressive path gives PPL 2.97. The chunked path is therefore removed, and `llama_context` forces `n_ubatch = 1` for `LLM_ARCH_QWEN35`.
3. MTP/NextN tensors (`blk.32`) are loaded but skipped during the forward pass; the `unused tensor ... ignoring` warnings at startup are expected.

## Verification

On an RTX 5060 Ti 16GB (Vulkan0):

- 34/34 layers offloaded (33 blocks + output layer)
- Natural text (README / CONTRIBUTING / docs) PPL = 2.9684, matching the `-ub 1` reference
- Repetitive text PPL = 1.0007
- Decode about 29-30 t/s, prefill about 30 t/s
- CPU backend works (about 2.3 t/s with 8 threads)
- Chat template and `-no-cnv` completion mode both work

## Build and run

```sh
cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build --config Release --target llama-cli --parallel 8

./build/bin/Release/llama-cli.exe \
  -m /path/to/Ornith-1.5-9B-Q8_0.gguf \
  -ngl 99 -c 4096 -cnv
```

## Known limitations

- Prefill runs one token at a time, so long prompts run at about 30 t/s.
- Chunked gated delta net is not implemented in this version; it needs to be rewritten and validated against the newer ggml semantics.
- Clean `build/` after switching llama.cpp versions; stale objects can cause random crashes.

# MiniCPM5-15B-A2.5B (minicpm5_moe) support

Adds runtime support for `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`
(`general.architecture = minicpm5_moe`). Backported from upstream
llama.cpp commits `e18d1b215054` ("models : add MiniCPM5 MoE support",
#32644) and `9777256c3130` ("convert: add MiniCPM5 tokenizer support",
#23384), adapted to the older model API used by this branch.

## Target model

- 28 layers: layer 0 is a dense FFN, layers 1-27 are MoE
- 2048 embd, 32 attention heads, 2 KV heads, head size 128, NEOX RoPE
- 160 routed experts, top-16, 1 shared expert, sigmoid gating with
  selection bias (`exp_probs_b`), top-k weight norm and scale 3.66
- gated attention: `attn_gate * sigmoid()` applied before `o_proj`
- tokenizer: GPT-2 BPE with the `minicpm5` pre-tokenizer

## Changed files

- `src/llama-arch.h` / `src/llama-arch.cpp`: `LLM_ARCH_MINICPM5_MOE`,
  the `minicpm5_moe` name and the tensor-name map
- `src/llama-model.cpp`: hparams, tensor loading, graph dispatch and
  NEOX RoPE registration
- `src/models/minicpm5-moe.cpp` (new), `src/models/models.h`,
  `src/CMakeLists.txt`: the graph implementation
- `src/llama-vocab.h` / `src/llama-vocab.cpp`: the `minicpm5`
  pre-tokenizer (two-pass digit/word split, `ignore_merges = true`)

## Backend independence

Only existing ggml ops are used; `ggml/src/ggml-cpu` and
`ggml/src/ggml-vulkan` are untouched. The graph uses `MUL_MAT` /
`MUL_MAT_ID`, `RMS_NORM`, `ROPE`, `FLASH_ATTN_EXT`/`SOFT_MAX`,
`ARGSORT` (160 columns), `GET_ROWS`, `SIGMOID`, `SILU`, `REPEAT`,
`CONCAT`, `CPY`, `ADD`/`MUL`/`SCALE`, all of which the Vulkan backend
implements for the types in this GGUF. No GPU was visible in the test
environment, so only the CPU backend was exercised here.

## Verification

- Token IDs are byte-identical to an upstream `llama-tokenize` build on
  mixed English/Chinese/digits/code input.
- 32-token greedy chat generation is identical to the upstream build.
- README PPL: 4.1964 (this build, AVX2) vs 4.1774 (upstream, AVX512).
  On the same build, toggling CPU repack (`-nr`), which is semantically
  a no-op, produced a larger KL difference (0.0151) than the two
  implementations (0.0102), so the gap is kernel numerics rather than a
  graph mismatch.
- CPU decode about 27 t/s with 8 threads on the 15B-A2.5B Q4_K_M file.

## Notes

- Conversion from HF is not included; the model was provided as GGUF.
- The upstream tool-call chat parser (`common/chat.cpp` changes) was not
  backported. The embedded Jinja chat template works without it.
