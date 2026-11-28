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
