<div align="center">

<img src="assets/logo.svg" alt="straw: run huge LLMs through a tiny pipe" width="620">

<br>

**Run a 1.5-trillion-byte language model on a machine with 1 GB of free RAM and no model on disk.**

<br>

![rust](https://img.shields.io/badge/rust-2024_edition-orange?logo=rust&logoColor=white)
![unsafe](https://img.shields.io/badge/unsafe-forbidden-brightgreen)
![cpu](https://img.shields.io/badge/CPU-only-blue)
![tests](https://img.shields.io/badge/tests-70_passing-brightgreen)
![models](https://img.shields.io/badge/models-Gemma_4_·_DeepSeek_V4.1_·_Kimi_K3.1_·_Muse_Glimmer_1.5_·_Qwen4_·_Mistral_5-8b5cf6)
![status](https://img.shields.io/badge/status-experimental-yellow)

[Quick start](#-quick-start) ·
[Tutorials](#-tutorials) ·
[Models](#-supported-models) ·
[How it works](#-how-it-works) ·
[CLI reference](#-cli-reference) ·
[FAQ](#-faq) ·
[Roadmap](#-roadmap)

<br>

<img src="assets/terminal.svg" alt="A real run: the 1.5 TB Kimi K3.1 Pro answering with 983 MB of RAM and no disk" width="860">

<sub>Output of a real run, re-typeset as an image: **no `--cache`, no `--state`, nothing written to disk.**</sub>

</div>

<br>

> ☕ *No GPUs were harmed in the making of this inference engine. Several network cables were mildly inconvenienced.*

## ✨ What is straw?

Big models don't fit in RAM, and often not on disk either. **straw** doesn't try to fit them. It reads a
model **straight from a web server** with HTTP `Range` requests, **one layer at a time**: it pulls only the
weights that layer needs, runs *all the tokens of the prompt* through them, keeps just the few-megabyte
hidden state, throws the weights away, and moves to the next layer. For mixture-of-experts models it
fetches **only the experts the router picked**.

| | |
|---|---|
| 🪶 **Tiny footprint** | A 1.5 TB model ran in **983 MB** of RAM. The working-memory budget is a flag (`--mem`). |
| 🌐 **Full network offload** | The model never has to touch your disk. A local cache is optional and only makes the *second* sip faster. |
| 🦀 **Safe Rust, one dependency** | `#![forbid(unsafe_code)]`, no GPU, no C, no Python at run time. HTTPS comes from `ureq`. |
| 🧩 **Pluggable models** | A model is one file plus one line. Gemma 4, DeepSeek V4.1 Flash, Kimi K3.1 Pro, Muse Glimmer 1.5, Qwen4 and Mistral 5 are in. |
| ✅ **Checked, not vibes** | Matches llama.cpp on tiny models (≤0.06% of logit range), tokenizers identical on real vocabularies, real weights answer correctly. |

> **Honest label on the tin:** it is *slow*. A token from the 1.5 TB model costs ~87 GB of traffic. straw
> is for the cases where "slow but works" beats "doesn't fit".

<details>
<summary><b>Table of contents</b></summary>

- [Quick start](#-quick-start)
- [Tutorials](#-tutorials)
  - [1. Your first prompt](#1-your-first-prompt)
  - [2. A giant model, zero disk](#2-a-giant-model-zero-disk)
  - [3. Make it faster](#3-make-it-faster)
  - [4. Skip the tokenizer](#4-skip-the-tokenizer)
  - [5. Check a model against llama.cpp](#5-check-a-model-against-llamacpp)
  - [6. Add your own model](#6-add-your-own-model)
  - [7. Serve an OpenAI-compatible API](#7-serve-an-openai-compatible-api)
- [Supported models](#-supported-models)
- [How it works](#-how-it-works)
- [CLI reference](#-cli-reference)
- [Benchmarks](#-benchmarks)
- [Correctness](#-correctness-what-was-actually-checked)
- [FAQ](#-faq) · [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap) · [Contributing](#-contributing) · [Credits & license](#-credits--license)

</details>

## 🚀 Quick start

You need a recent stable Rust toolchain (the crate uses the 2024 edition) and an internet connection.

```bash
git clone https://github.com/agustinastie2/Http-engine.git
cd Http-engine
cargo build --release

# the default model: Gemma 4 26B A4B (14.4 GB), streamed from Hugging Face
./target/release/straw -p "Write a haiku about a straw sipping the ocean."
```

That's it: no model download step, no Python, no GPU. The first token takes a while because the weights
travel over the network; see [Make it faster](#3-make-it-faster).

```bash
./target/release/straw -h                          # flags + the list of supported models
./target/release/straw URL_OR_PATH --check         # validate a model and print its cost per token
```

## 📚 Tutorials

### 1. Your first prompt

Start small: Gemma 4 **E2B** is 3.4 GB and reads 1.4 GB per token.

```bash
E2B=https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/main/gemma-4-E2B_q4_0-it.gguf

./target/release/straw $E2B -p "Write a haiku about a straw sipping the ocean." -n 40
```

The reply is printed as it is generated, and one summary line goes to stderr. Example reply from this model:

```text
Ocean meets the straw,
Cool waves pass the thirsty reed,
Salt water fills it.
```

Two things worth knowing:

- Prompts are wrapped in the model's **chat template**. Add `--raw` to send your text as-is (useful for
  "complete this sentence" tests, and it keeps prompts short, which matters for big MoE models).
- Output is **greedy** by default. Use `--temp 0.8 --topk 64` for sampling.

### 2. A giant model, zero disk

This is what straw is for. **Kimi K3.1 Pro** is 2.8 trillion parameters in 33 shards (1.5 TB).

**Step 1: ask what it will cost, without downloading any weights.**

```bash
KIMI=https://huggingface.co/DevQuasar/moonshotai.Kimi-K3.1-Pro-GGUF/resolve/main/MXFP4_MOE/moonshotai.Kimi-K3.1-Pro-MXFP4_MOE-00001-of-00033.gguf

./target/release/straw $KIMI --check
```

```text
kimi-k31 ok: 93 layers (69 KDA, 24 MLA); a decoded token reads ~87.0 GB (61.2 GB dense + 25.8 GB routed experts)
```

`--check` opens all 33 shard headers, verifies that every tensor the model needs exists with the expected
type, and prints the traffic per decoded token. Divide by your bandwidth to plan: 87 GB at 100 MB/s ≈ 15 minutes.

**Step 2: run it with a *short, raw* prompt.**

```bash
./target/release/straw $KIMI --raw -p "The capital of France is" -n 2 --conns 16 --mem 512M
```

```text
 Paris.
[straw] prompt 5 tok in 1009.2s | 2 new in 425.9s | fetched 248387 MB | experts fetched 7180 | peak RSS 983 MB | mem 512 MB
```

Why short and raw? Without a cache, every prompt token routes to its own experts and straw must fetch the
union of them: 1 token ≈ 87 GB, 5 tokens ≈ 160 GB, 10 tokens ≈ 290 GB. A chat-template prompt is ~30 tokens and
would touch roughly 40% of every layer's experts. Keep prompts short, or add a cache.

**Step 3: read the summary line** (all flags and fields are explained in the [CLI reference](#-cli-reference)).

### 3. Make it faster

Nothing below is required. Each option trades something for speed:

| you want | use | what it costs |
|---|---|---|
| more throughput from the network | `--conns 16` | more simultaneous connections (some proxies answer HTTP 429, then use fewer) |
| the *second* token / run to be fast | `--cache model.cache` | local disk (it's a sparse file; only what you touch is stored) |
| a cache that fits a small disk | `--cache model.cache --cache-max 40G` | fills once, then everything else passes through |
| fewer bytes for Q8_0-heavy models | `--squeeze` | **lossy**: Q8_0 weights are served as Q4_0 (Kimi's dense part: 61 GB → ~33 GB) |
| bigger prompt blocks (fewer refetches) | `--mem 2G` | RAM: more tokens share one weight fetch |
| KV cache / recurrent state out of RAM | `--state ./state` | disk; only the running layer's state is resident |
| a 4x smaller KV cache (long contexts) | `--kv q8` | **lossy**; the default `--kv f16` is already half of f32, `--kv f32` is exact |

Measured effect of connections (Gemma E2B, one 1.4 GB pass over the same link): **1 connection ≈ 177 s, 12 connections ≈ 25 s.**
Measured effect of the cache (Gemma 26B): a rerun fetched **0 MB** and ran at ~1 token/s.

```mermaid
flowchart TD
    A[Run a model] --> B{Is the GGUF already on your disk?}
    B -- yes --> C["straw ./model.gguf -p ..."]
    B -- no --> D["straw URL -p ..."]
    D --> E{Spare disk and more than one prompt?}
    E -- no --> F[Add nothing. Zero disk, works as is.]
    E -- yes --> G["--cache FILE   (--cache-max SIZE on a small disk)"]
    G --> H{Dense weights bigger than your disk, and some quality loss is fine?}
    H -- yes --> I["--squeeze"]
    H -- no --> J[Done]
```

### 4. Skip the tokenizer

The tokenizer for a 160K-token vocabulary needs ~130 MB of RAM. If you don't want to load it (or want to feed token ids from your own pipeline), skip it:

```bash
# turn text into token ids (nothing is downloaded but the vocabulary)
./target/release/straw $E2B -p "Hello there" --encode
# -> 2,105,2364,107,9259,993,106,107,105,4368,107

# ids in, ids out, no tokenizer loaded
./target/release/straw $E2B --ids 2,105,2364,107,9259,993,106,107,105,4368,107 -n 20 --mem 8M
```

With `--mem 8M` the 26B model peaks around **51 MB** of RAM (see [Benchmarks](#-benchmarks)). Generated ids are
printed comma-separated; straw has no ids-to-text command, so decode them with the model's tokenizer.

### 5. Check a model against llama.cpp

`tools/mktiny.py` writes a **tiny random-weight GGUF** with llama.cpp's exact tensor names and hyperparameters,
small enough to run in a second but shaped so every special path (sparse attention, compressors, engram, KDA,
the residual stack) fires. Compare the two engines' logits:

```bash
python3 tools/mktiny.py deepseek41 tiny.gguf --gguf-py ~/llama.cpp/gguf-py      # or: kimi-k31, muse-glimmer, qwen4exp, nemochonk

# reference logits from llama.cpp (build llama-debug from its examples/)
llama-debug -m tiny.gguf -p "abcdefghijklmnop" --save-logits --logits-output-dir ref -ngl 0 -fit off -ctk f32 -ctv f32 -fa off

# straw on the same token ids (llama-debug prints them: here 3..18)
./target/release/straw tiny.gguf --ids 3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 --logits straw.bin --kv f32
```

```python
import struct
f = lambda p: struct.unpack("<%df" % (len(open(p, "rb").read()) // 4), open(p, "rb").read())
a, b = f("straw.bin"), f("ref/llamacpp-tiny.bin")
print("max |diff| =", max(abs(x - y) for x, y in zip(a, b)), " range =", max(b) - min(b))
```

Use **F32** weights, an f32 KV cache on both sides and plain attention (`-fa off`) for an exact comparison. Quantized random models can disagree through top-k flips; see
[Correctness](#-correctness-what-was-actually-checked).

### 6. Add your own model

A model is **one file plus one line**.

1. Create `src/models/<name>.rs` exporting `pub const ENTRY: Entry` (the `general.architecture` string, a chat
   template function, end-of-turn ids, a `load` function) and implement the `Engine` trait:
   `pass(tokens, want_logits)`, `pos()`, `reset()`, `block()`, `stats()`, `check()`. The chat template takes the whole
   conversation (`&[Msg]`), not just one prompt.
2. Register it in `MODELS` in `src/models/mod.rs`.
3. Reuse the shared pieces in `models/mod.rs`: `mm` / `mm_groups` (streamed matmul), `attend` / `attend_parts`
   (flash-style attention), `kv_store` (RAM or disk), `rms`, `rope`, `sigmoid`, `softplus`, plus the `Pipe`
   from `gguf.rs` for streaming weights (and a second `Pipe` for experts).
4. Validate with [tutorial 5](#5-check-a-model-against-llamacpp): add the architecture to `tools/mktiny.py`.

New quant types go in `quant.rs` (`block()` in `gguf.rs` knows their sizes); tokenizers in `tok.rs`.

### 7. Serve an OpenAI-compatible API

```bash
./target/release/straw $E2B --serve                      # http://127.0.0.1:8080/v1
./target/release/straw $E2B --serve --port 9000 --api-key s3cret --ctx 8192
```

Anything that speaks the OpenAI API can use it: `POST /v1/chat/completions` and `POST /v1/completions` (both with
`"stream": true`), `GET /v1/models`, `GET /health`.

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about a straw."}],
  "max_tokens": 60, "stream": true }'
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="s3cret")
r = c.chat.completions.create(model="straw", messages=[{"role": "user", "content": "Hi!"}], max_tokens=40)
print(r.choices[0].message.content, r.usage.prompt_tokens_details.cached_tokens)
```

**The context survives between requests.** The server remembers every token it has run. When the next request
starts with exactly that history (a chat client resending the conversation plus its new message), only the *new*
tokens are prefilled, so the weights are not streamed again for text the model has already seen. `usage.prompt_tokens_details.cached_tokens`
tells you how many tokens were reused. Measured on Gemma 4 E2B: turn 2 reused 30 of 45 prompt tokens, turn 3 reused 52 of 71.
A request that does not continue the context simply starts over (a *different* conversation, an edited
history, or text cut by a `stop` string); the sliding-window caches and the recurrent state cannot be rewound.

| request field | support |
|---|---|
| `messages` (`system`, `user`, `assistant`; text, or an array of `text` parts) | yes |
| `stream`, `stream_options.include_usage` | yes (Server-Sent Events, `data: [DONE]`) |
| `max_tokens` / `max_completion_tokens`, `stop` (up to 4), `seed` | yes |
| `temperature` (0 = greedy), `top_p`, `top_k` (extension) | yes; omitted fields fall back to `--temp`, `--topk` |
| `n` > 1, `tools`, images, `logprobs` | rejected with a 400 |

| flag | meaning |
|---|---|
| `--serve` | run the server instead of answering one prompt |
| `--host H` / `--port P` | listen address (default `127.0.0.1:8080`; straw warns if you bind elsewhere without a key) |
| `--api-key KEY` | require `Authorization: Bearer KEY` on `/v1/*` (or set `STRAW_API_KEY`) |
| `--ctx N` | most tokens (prompt + reply) a conversation may hold, default 4096; longer prompts get `context_length_exceeded` |
| `--queue N` | requests allowed to wait for the model, default 8; more get `503` |
| `--model-name NAME`, `--max-body SIZE` | id reported by the API; largest request body (default 4M) |

Limits worth knowing: there is **one model context**, so requests run one at a time (a client that disconnects
cancels its generation and frees the model) and two conversations taking turns will not share the cache. The
server uses plain HTTP on `std::net`: put a reverse proxy in front of it for TLS. Multi-turn chat templates for
Gemma are built from its single-turn format; DeepSeek's and Kimi's follow the same pattern but only their
single-turn forms were verified against real weights. The same goes for Muse Glimmer, Qwen4 and Mistral 5, whose
templates follow the ones in their GGUFs.

## 🧠 Supported models

| `arch` | Model (GGUF) | Size | Read per token | Status |
|---|---|---:|---:|---|
| `gemma4` | [Gemma 4 26B A4B (MoE)](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) *(default)* | 14.4 GB | 2.4 GB | matches llama.cpp, real runs |
| `gemma4` | [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) | 3.4 GB | 1.4 GB | matches llama.cpp, real runs |
| `deepseek41` | [DeepSeek V4.1 Flash 1017](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1017-GGUF) (Q2_K, 6 shards) | 335 GB | 11.7 GB | tiny models match llama.cpp; **real weights answer correctly** |
| `kimi-k31` | [Kimi K3.1 Pro](https://huggingface.co/DevQuasar/moonshotai.Kimi-K3.1-Pro-GGUF) (MXFP4_MOE, 33 shards) | 1.5 TB | 87 GB | tiny models match llama.cpp; **real weights answer correctly** (pure network, no disk) |
| `muse-glimmer` | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (dense, Q4_K) | 15.7 GB | 14.9 GB | tiny models match llama.cpp; **real weights answer correctly** |
| `qwen4exp` | [Qwen4-35B-A3B](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (Q4_K_M, 3 shards) | 33 GB | 3.3 GB | tiny models match llama.cpp; **real weights answer correctly** |
| `nemochonk` | [Mistral 5 Nano preview](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) (MXFP4) | 53 GB | 5.5 GB | tiny models match llama.cpp; **real weights answer correctly** |
| `nemochonk` | [Mistral 5 Flash preview](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF) (MXFP4, 3 shards) | 233 GB | 20.3 GB | shares Nano's code; real headers checked, never run |

Sharded models are opened from the URL of their **first** shard (`…-00001-of-00033.gguf`); the siblings are found
automatically. The Kimi GGUF is a community upload; any URL or path to a compatible GGUF works instead.

Chat templates skip the thinking channel. Qwen4 is told its reasoning effort is off; Mistral 5 has no such
setting (at `low` it still opens a `[THINK]` block), so straw asks for `low` and hands it an empty, closed one. For Mistral 5 use GGUFs with llama.cpp's `nemochonk`
architecture: the community `mistral5` files name their tensors differently and are not supported.

**Supported tensor types:** F32, F16, BF16, Q4_0, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, MXFP4, IQ4_NL. A GGUF using another type
stops with a clear "unsupported ggml type" message rather than guessing.

<div align="center">
<img src="assets/per-token.svg" alt="Share of each model read per decoded token" width="860">
</div>

> ☕ *Why did the expert cross the network? Only 16 of the 896 were invited.*

## 🔧 How it works

<div align="center">
<img src="assets/pipeline.svg" alt="HTTP range requests feed a weight pipe that feeds one layer at a time" width="860">
</div>

- **Layer-major.** A pass takes a block of tokens through layer 0, then 1, … Within a layer the weight tensors
  arrive in row-chunks, are multiplied against all tokens of the block, and are dropped. Batching the prompt means
  each weight is fetched once per block instead of once per token.
- **Experts on demand.** In an MoE layer the router runs first; only the experts it picked for the block are fetched
  (8 of 128, 6 of 384, 16 of 896 per token) on a second pipe, *while the dense half of the layer computes*.
- **Pipelined.** `--conns` parallel range requests run ahead of the compute, never further than the budget allows.
- **Flash-style attention.** One shared `attend()` streams K/V through in blocks with an online softmax (running
  max and sum), so no score vector is ever materialised and the KV cache can live on disk (`--state`). It handles
  grouped-query attention, sliding windows, attention sinks, indexer-selected sparse cells, distinct K/V widths
  (absorbed MLA) and several caches folded into one softmax. Long contexts are cut into fixed blocks that worker
  threads read, decode and attend to independently (split-K); the partial softmaxes are merged in block order, so the
  result does not depend on the thread count.
- **KV precision.** Cached K/V rows are stored as f16 by default (`--kv f16`, half the memory of f32), or Q8
  blocks (`--kv q8`, about a quarter) or exact f32 (`--kv f32`). RAM and disk stores share one codec and return
  bit-identical values; rows are decoded to f32 once per block and shared by every head of a KV group.
- **State on disk.** With `--state DIR`, KV caches and the recurrent state of linear-attention layers (Kimi,
  Qwen4, Mistral 5) are files; only the running layer's state is in RAM.
- **Kernels.** Q8_0, Q4_0, Q2_K, Q4_K, Q5_K, Q6_K, MXFP4, IQ4_NL, BF16/F16/F32 in safe Rust, row-parallel with
  `std::thread::scope`. Every format is checked against gguf-py's reference dequantizer.
- **Sources.** HTTP range / local file / split-GGUF shards, optionally wrapped by a sparse local cache and a
  Q8_0→Q4_0 "squeeze" view.

<div align="center">
<img src="assets/ram.svg" alt="Model size versus RAM actually used" width="860">
</div>

> ☕ *Memory leaks: none. We never hold anything long enough to leak it.*

## 💻 CLI reference

```text
straw [SOURCE] [-p PROMPT | --ids 2,105,...] [options]
```

| flag | meaning |
|---|---|
| `SOURCE` | GGUF URL or path (default: Gemma 4 26B A4B on Hugging Face). Sharded: give the first shard. |
| `-p TEXT` | prompt, wrapped in the model's chat template |
| `--raw` | don't apply the chat template |
| `--ids LIST` | comma-separated token ids instead of text (no tokenizer loaded; prints ids) |
| `-n N` | max new tokens (default 64) |
| `--temp T` / `--topk K` / `--topp P` / `--seed S` | sampling (default: greedy; `--topk` 64; `--topp` 1 = off) |
| `--mem SIZE` | working-memory budget: `4M`, `256M` (default), `2G` |
| `--conns N` | parallel range requests (default 8) |
| `--threads N` | compute threads (default: all cores) |
| `--cache FILE` | keep fetched ranges in a sparse local file, reused across runs |
| `--cache-max SIZE` | stop adding to `--cache` once it holds this many bytes |
| `--squeeze` | **lossy**: serve every large Q8_0 weight as Q4_0 (use with `--cache`) |
| `--kv TYPE` | KV cache precision: `f16` (default), `f32` (exact), `q8` (smallest, lossy) |
| `--state DIR` | keep KV caches and recurrent state in files instead of RAM |
| `--check` | validate the model's tensors and print the cost per decoded token, then exit |
| `--encode` | print the prompt's token ids and exit |
| `--top K` | debug: print the K best next tokens with logits, then exit |
| `--logits FILE` | write the last prompt token's logits (f32 little-endian) and exit |
| `--serve` | OpenAI-compatible HTTP server (`--host`, `--port`, `--api-key`, `--ctx`, `--queue`, `--model-name`, `--max-body`: see [tutorial 7](#7-serve-an-openai-compatible-api)) |

**Environment:** `HF_TOKEN` (Bearer token, sent only to the original host, for gated repos) ·
`SSL_CERT_FILE` (CA bundle for HTTPS, e.g. behind a corporate proxy) · `HTTPS_PROXY` (honoured).

**The summary line** printed to stderr:

```text
[straw] prompt 5 tok in 1009.2s | 2 new in 425.9s (0.005 tok/s) | fetched 248387 MB, net/disk wait 1755.5s |
        resident norms 16.0 MB | experts fetched 7180 | peak RSS 983 MB | load 39.4s | mem 512 MB, block 116
```

| field | meaning |
|---|---|
| `prompt N tok in T` | prefill: tokens and wall time |
| `N new in T` | generated tokens and decode time |
| `fetched` | bytes pulled from the origin (network, or disk for a local file) |
| `net/disk wait` | time compute spent waiting for weights (≈ how network-bound you are) |
| `resident norms` | the small always-resident tensors (norm scales, biases) |
| `experts fetched` | expert slabs fetched (sum over layers and passes) |
| `peak RSS` | peak resident memory of the process |
| `mem`, `block` | your budget, and how many prompt tokens share each weight fetch |

## 📊 Benchmarks

Measured on a 4-core, 16 GB machine with ~57 GB of free disk, over a ~150 MB/s link.

**Kimi K3.1 Pro: real weights, pure network offload** (1.5 TB, 33 shards; **no cache, no state, no squeeze**):

| prompt | output | traffic | time | peak RSS |
|---|---|---:|---:|---:|
| "Hello" (1 token) | " World" | 87 GB (1472 experts = 16 × 92 layers) | 8 min | 945 MB |
| "The capital of France is" (5 tokens, +1 decoded) | **" Paris."** | 248 GB (160 GB prefill + 87 GB decoded token) | 24 min | 983 MB |

**DeepSeek V4.1 Flash: real weights** (335 GB Q2_K), prompt "What is the capital of France?":

| run | answer | fetched | peak RSS |
|---|---|---:|---:|
| `--cache --conns 16` | "The capital of France is \*\*" (6 tokens) | 32 GB of 335 GB | 603 MB |
| `--squeeze --cache-max 20G --conns 12` (lossy, cache capped at 20 GB) | "The capital of France is **\*\*Paris\*\***." | 45 GB | 1.2 GB |

**Gemma 4 26B A4B**, `--ids` mode, local file: the memory knob.

| `--mem` | peak RSS | tok/s (decode) |
|--------:|---------:|---------------:|
| 8M | 51 MB | 0.66 |
| 32M | 61 MB | 1.0 |
| 128M | 165 MB | 1.35 |
| 512M | 398 MB | 1.33 |

**Time per decoded token, uncached**, from `--check` (traffic) at 100 MB/s:

| model | per token | ≈ time |
|---|---:|---:|
| Gemma 4 26B A4B | 2.4 GB | 24 s |
| DeepSeek V4.1 Flash (Q2_K) | 11.7 GB | 2 min |
| Kimi K3.1 Pro (MXFP4_MOE) | 87 GB | 15 min |

Not counted in `--mem`: the KV cache (f16 by default, so about 220 KB/token on the 26B, or 440 KB with `--kv f32`; sliding layers
cap at their window), unless you use `--state`; and the tokenizer (~130 MB, skipped with `--ids`).

> ☕ *It's not slow. It's artisanal.*

## ✅ Correctness: what was actually checked

- **Tiny random-weight models vs llama.cpp.** On F32 weights straw matches llama.cpp's logits to **≤0.06% of range
  (cosine 1.000000)** over 9 prompts for DeepSeek and 7 for Kimi. Results are bit-identical for any block size and with
  state in RAM or on disk.
- **KV cache precision.** Logits against the same model with an f32 cache, as a share of the logit range (tiny random
  models, `--logits`, a 70-token prompt): **f16 0.02% (DeepSeek), 0.003% (Kimi)**; q8 4.5% and 0.19%. On real
  Gemma 4 E2B, f32, f16 and q8 all print the identical 53-token greedy answer; distribution shift (KL against the
  previous release) is 2.2e-5 nats for f32, 2.7e-5 for f16 and 4.5e-5 for q8. So **f16 costs about as much as the
  float reordering below, q8 costs visibly more** (4.5% on the tiny DeepSeek model), which is why it is opt-in.
- **Attention rewrite.** The new attention (8-lane dot, split-K merge) changes the order of float additions. With the
  old summation order restored it reproduces the previous release's logits **byte for byte** on Gemma E2B; with the new
  order, `--kv f32` agrees with the previous release to within 4e-6 (absolute logits) on the tiny models, and to 1.3% of the logit range
  (max over a 262k vocabulary, KL 2.2e-5 nats, same argmax and same text) on real Gemma, because the int8 activation
  quantisation turns any rounding difference into a small, harmless shift. The llama.cpp comparison above was run
  before this change.
- **Server.** Checked with the official `openai` Python client (chat, streaming with usage, completions with `stop`,
  typed errors) against tiny DeepSeek and Kimi models and a real Gemma 4 E2B; a resent conversation gives the same
  tokens as the same text sent fresh, with and without `--state`.
- **Tokenizers.** Byte-level BPE with the `joyai-llm` and `kimi-k2` pre-tokenizers, using llama.cpp's own Unicode
  tables: **38/38** identical to `llama-tokenize` on a multilingual stress set, for the *real* DeepSeek and Kimi
  vocabularies, special tokens included.
- **Kernels.** Q8_0, Q2_K, MXFP4, IQ4_NL, BF16 dequantization match gguf-py exactly (golden tests).
- **Real headers.** `--check` validates every tensor the module needs against the real 6-shard DeepSeek and 33-shard
  Kimi GGUFs.
- **Real weights.** DeepSeek and Kimi both produce correct, coherent answers (above). A factual answer from 93 layers
  of real MXFP4 weights is strong evidence the whole stack is right: a bug gives garbage, not " Paris."
- **Muse Glimmer, Qwen4, Mistral 5 on tiny models.** With F32 weights, an f32 cache and llama.cpp's `-fa off`,
  straw's logits are within 2e-5 (absolute) of llama.cpp's, with sparse selection, multi-block prompts and disk
  state exercised. With quantized weights the two differ more (both quantise activations); measured against the
  same weights dequantized to F32, straw's error is about the same as llama.cpp's or smaller.
- **Their tokenizers.** `llama4`, `inkling2`, `qwen4` and `tekken-num3` are identical to
  `llama-tokenize` on six randomised multilingual texts of 21k–27k tokens, with the real vocabularies.
- **Their real weights.** Muse Glimmer 1.5 (Q4_K), Qwen4-35B-A3B (Q4_K_M) and Mistral 5 Nano (MXFP4) each answer
  "What is the capital of France?" with Paris, in about 1.1–1.3 GB of RAM. Mistral 5 Flash has not been run.
- **Gemma.** Greedy output matches llama.cpp on 8 of 10 prompts (26B); the others diverge where the top two tokens
  are 0.12–0.25 logits apart.

**Known caveats.** With *all* quant types at once on a random model, straw and llama.cpp can disagree: top-k
decisions (the indexer's 4 of 40 cells, 2 of 8 experts) flip on rounding noise, in opposite directions in each
engine. That is a property of random weights, not evidence either engine is wrong. There is no numerical
comparison with llama.cpp on the real Kimi weights; it cannot run a 1.5 TB model on this machine.

> ☕ *unsafe blocks: 0. Our dependencies are on their own.*

## ❓ FAQ

<details>
<summary><b>How is this different from just using mmap or swap?</b></summary>

If the model is already on your disk, a local file works with straw too (`straw ./model.gguf`). The point is the
case where it *isn't*: straw reads exactly the byte ranges it needs from a remote server, in the order it needs
them, with the whole prompt batched through each layer so every weight is fetched once per pass. It also never
touches disk unless you ask it to.
</details>

<details>
<summary><b>Is it fast?</b></summary>

No. Speed is link bandwidth divided by "bytes per token" (see the table above). It is built to make otherwise
impossible runs *possible*. A cache, more connections and a bigger `--mem` make it faster.
</details>

<details>
<summary><b>Does my prompt leave my machine?</b></summary>

No. The server only sees range requests for weight files. Tokenization and inference happen locally.
</details>

<details>
<summary><b>Can I use a private or gated model?</b></summary>

Set `HF_TOKEN`; it is sent as a Bearer token to the original host only, never to the CDN it redirects to.
</details>

<details>
<summary><b>Which quantizations work?</b></summary>

Whatever the GGUF stores, as long as it is F32, F16, BF16, Q4_0, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, MXFP4 or IQ4_NL. Other types
(Q3_K, IQ2_XXS, …) stop with an "unsupported ggml type" message.
</details>

<details>
<summary><b>Why GGUF and not safetensors?</b></summary>

One tensor table with byte offsets makes range requests trivial, quantization is already done, and llama.cpp can run
the identical file, which is how the ports are verified.
</details>

<details>
<summary><b>Is there a chat / REPL mode?</b></summary>

There is no terminal REPL, but `--serve` ([tutorial 7](#7-serve-an-openai-compatible-api)) keeps one context across requests and speaks the OpenAI API, so any OpenAI-compatible chat UI works. `-p` is still one prompt in, one reply out.
</details>

<details>
<summary><b>Why does Gemma 26B print <code>&lt;|channel&gt;thought&lt;channel|&gt;</code> first?</b></summary>

That is the model's own (empty) thinking channel. It is a real token the model emits; straw prints it as-is.
</details>

<details>
<summary><b>Does it run on macOS / Windows / ARM?</b></summary>

It is portable std-only Rust, but it has only been built and tested on Linux x86-64 here.
</details>

<details>
<summary><b>Is "safe Rust" the whole story?</b></summary>

straw's own code forbids `unsafe`. Its dependencies (the TLS stack inside `ureq`) are ordinary crates that do use it.
</details>

## 🩺 Troubleshooting

<details>
<summary><b><code>HTTP 429</code> from the server or a proxy</b></summary>

Too many simultaneous connections. Lower `--conns` (try 4) or wait a minute. Opening a model with many shards also
makes one request per shard.
</details>

<details>
<summary><b>TLS / certificate errors behind a proxy</b></summary>

Point `SSL_CERT_FILE` at your CA bundle; straw trusts exactly the certificates in that file.
</details>

<details>
<summary><b>It's slower than the numbers above</b></summary>

Run `straw URL --check` to see the traffic per token, then look at `net/disk wait` in the summary line: if it is close
to the total time, you are network-bound. Raise `--conns`, add `--cache`, or shorten the prompt (every prompt token
adds experts to fetch).
</details>

<details>
<summary><b><code>unsupported architecture "…"</code></b></summary>

The GGUF's `general.architecture` isn't registered. Run `straw -h` for the list, or [add a model](#6-add-your-own-model).
</details>

<details>
<summary><b>Out of memory</b></summary>

Lower `--mem` (fewer prompt tokens per block), add `--state DIR` to keep KV caches and recurrent state in files, and
use `--ids` to skip loading the tokenizer.
</details>

<details>
<summary><b>The download link "expired" mid-run</b></summary>

Hugging Face hands out signed CDN links. straw re-resolves them and retries with backoff automatically.
</details>

## 🧭 Roadmap

**Not implemented yet** (an honest list):

- [ ] Speculative decoding from prompt-lookup drafts (needs exact rollback of recurrent state)
- [ ] An expert-aware cache policy (pin the dense weights, LRU the experts)
- [ ] Several conversation slots (and batching their tokens through one weight stream) in the server
- [ ] Tool calling, images and `n > 1` in the server
- [ ] More architectures (the registry makes each one a file; see [tutorial 6](#6-add-your-own-model))
- [ ] SIMD-tuned weight kernels (the attention dot is already written for the vectoriser; the matmuls are portable safe Rust)

**Done:** layer-major streaming · on-demand experts · flash-style attention · split GGUF · Q8_0/Q4_0/Q2_K/Q4_K/Q5_K/Q6_K/MXFP4/IQ4_NL/BF16
kernels · exact tokenizers · disk-backed KV and recurrent state · capped cache · squeeze · six model families · f16/q8 KV cache ·
split-K threaded attention · OpenAI-compatible server with context reuse.

## 🤝 Contributing

```bash
cargo test --release            # 70 tests: kernels vs gguf-py goldens, GGUF/shard parsing, pipe, cache, tokenizers, attention, KV codecs, JSON, sampler, session, server
cargo test --release -- --ignored --nocapture bench_attention   # attention timings (f32/f16/q8, 1 vs N threads)
python3 tools/mkassets.py       # regenerate the README images in assets/
```

Ground rules: keep `#![forbid(unsafe_code)]`, add a test with every kernel or tokenizer rule, and verify new
architectures with `tools/mktiny.py` against llama.cpp *before* trusting real weights.

**Layout**

```text
src/main.rs            CLI
src/gguf.rs            GGUF parser; HTTP / file / split-shard / cache / squeeze sources; the weight pipe
src/quant.rs           kernels (dot products, dequantization, requantization)
src/tok.rs, unicode.rs tokenizers and llama.cpp's Unicode category tables
src/models/mod.rs      model registry, split-K flash-style attention, shared helpers
src/models/kv.rs       KV stores (RAM / disk) and the f32 / f16 / q8 row codec
src/session.rs         one reusable context: prefix reuse, stop strings, cancellation
src/server.rs, json.rs OpenAI-compatible HTTP server (std::net) and its JSON parser
src/sampler.rs         greedy / temperature / top-k / top-p sampling
src/models/*.rs        gemma4 · deepseek41 · kimi_k31 · muse_glimmer · qwen4 · mistral5
tools/mktiny.py        tiny test-model generator       tools/mkassets.py   README images
```

## 🙏 Credits & license

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** and its `gguf-py`: the reference every port is checked against;
  quantization constants and `src/unicode.rs` (generated from its Unicode tables, MIT licensed) come from there.
- **DeepSeek**'s `inference/model.py` and **Moonshot**'s Kimi release, **Google**'s Gemma 4, **Meta**'s Muse
  Glimmer, **Alibaba**'s Qwen4, **Mistral AI**'s Mistral 5, and the people who published GGUFs (ggml-org,
  meta-models, DevQuasar).
- **[ureq](https://github.com/algesten/ureq)** for the HTTPS client.

**License:** this repository does not have a license file yet; add one before reusing the code. Model weights keep
their own licenses (see each model card; DeepSeek V4.1 is MIT, Gemma 4 is listed as Apache-2.0, Kimi K3.1 Pro uses its
own "Kimi K3.1 Pro License").

<div align="center">

> ☕ *Q: How does a 2.8-trillion-parameter model feel about a 16 MB budget?*
> *A: Compressed, but still fully expressive.*

<sub>Built with patience and a very long straw.</sub>

</div>
