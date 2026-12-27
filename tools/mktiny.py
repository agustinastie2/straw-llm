#!/usr/bin/env python3
"""Write a tiny random-weight GGUF for a supported architecture, with llama.cpp's exact tensor names
and hparams, so straw can be checked against llama.cpp on a model that fits in a test.

    mktiny.py deepseek41 OUT.gguf --gguf-py /path/to/llama.cpp/gguf-py

The files hold F32 weights (nemochonk also the BF16 and MXFP4 tensors its real files have); run `llama-quantize` with --tensor-type overrides (see tools/README or
the check scripts) to get the real Q8_0 / Q2_K / MXFP4 / IQ4_NL mix. Window, top-k and hash sizes
are tiny on purpose so the sparse-attention, compressor and engram paths fire within a few tokens.
"""
import argparse, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("arch", choices=["deepseek41", "kimi-k31", "muse-glimmer", "qwen4exp", "nemochonk"])
ap.add_argument("out")
ap.add_argument("--gguf-py", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--flash", action="store_true", help="nemochonk: Mistral 5 Flash's decay clamp and router bias space")
a = ap.parse_args()
sys.path.insert(0, a.gguf_py)
import gguf

rng = np.random.default_rng(a.seed)
SPECIAL = ["<bos>", "<eos>", "<pad>"]
CHARS = [chr(c) for c in list(range(97, 123)) + list(range(65, 91)) + list(range(48, 58))]
TOKENS = SPECIAL + CHARS
V = len(TOKENS)


def add_vocab(w, pre):
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(TOKENS)
    w.add_token_types([3, 3, 3] + [1] * len(CHARS))
    w.add_token_merges(["Z Y"])
    w.add_bos_token_id(0)
    w.add_eos_token_id(1)
    w.add_pad_token_id(2)
    w.add_add_bos_token(False)


def arr(w, key, vals, kind="u32"):
    t = {"u32": gguf.GGUFValueType.UINT32, "u64": gguf.GGUFValueType.UINT64}[kind]
    w.add_key_value(key, [int(v) for v in vals], gguf.GGUFValueType.ARRAY, sub_type=t)


def mat(w, name, *ne, scale=None, kind="w"):
    """ne is the GGUF (fastest-first) shape; numpy gets it reversed."""
    shape = tuple(reversed(ne))
    if kind == "ones":
        x = np.ones(shape, dtype=np.float32)
    elif kind == "norm":  # a norm gain that is not all ones, so a swapped or skipped weight shows
        x = (1.0 + 0.3 * rng.standard_normal(shape)).astype(np.float32)
    elif kind == "zeros":
        x = np.zeros(shape, dtype=np.float32)
    else:
        s = scale if scale is not None else 1.0 / np.sqrt(ne[0])
        x = (rng.standard_normal(shape) * s).astype(np.float32)
    w.add_tensor(name, x)


def deepseek41():
    d, nl, nh, hd, rd = 256, 6, 4, 64, 16
    qlr, og, olr, win = 64, 2, 32, 4
    ne, nu, ffe = 8, 2, 64
    hc, sink_it = 4, 3
    ix_h, ix_d, ix_k = 8, 32, 3  # many heads: with few, ReLU scores tie at exactly 0 and top-k order is ambiguous
    ratios = [0, 0, 2, 2, 1, 1]
    kv_src, ix_src, cand = [2, 4], [2, 4, 5], 4
    eng_layers, ngram, eheads, ehd = [1, 3], 3, 2, 32
    cols = (ngram - 1) * eheads
    primes = [101, 103, 107, 109, 113, 127, 131, 137]
    offs = np.concatenate([[0], np.cumsum(primes)[:-1]]).tolist()
    mult = [int(x) for x in rng.integers(1_000_000, 90_000_000, size=len(eng_layers) * ngram)]
    pad_id = 2
    tmap = [int(i % 50) for i in range(V)]
    mix = (2 + hc) * hc

    w = gguf.GGUFWriter(a.out, "deepseek41")
    p = "deepseek41."
    w.add_name("tiny-deepseek41")
    w.add_uint32(p + "block_count", nl)
    w.add_uint32(p + "context_length", 4096)
    w.add_uint32(p + "embedding_length", d)
    w.add_uint32(p + "attention.head_count", nh)
    w.add_uint32(p + "attention.head_count_kv", 1)
    w.add_string(p + "rope.scaling.type", "yarn")
    w.add_float32(p + "rope.scaling.factor", 4.0)
    w.add_uint32(p + "rope.scaling.original_context_length", 64)
    w.add_float32(p + "rope.scaling.yarn_beta_fast", 32.0)
    w.add_float32(p + "rope.scaling.yarn_beta_slow", 1.0)
    w.add_float32(p + "rope.freq_base", 10000.0)
    w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32(p + "expert_count", ne)
    w.add_uint32(p + "expert_used_count", nu)
    w.add_uint32(p + "expert_gating_func", 4)
    w.add_uint32(p + "attention.key_length", hd)
    w.add_uint32(p + "attention.value_length", hd)
    w.add_uint32(p + "rope.dimension_count", rd)
    w.add_uint32(p + "attention.q_lora_rank", qlr)
    w.add_uint32(p + "attention.sliding_window", win)
    w.add_uint32(p + "expert_feed_forward_length", ffe)
    w.add_uint32(p + "expert_shared_count", 1)
    w.add_float32(p + "expert_weights_scale", 1.5)
    w.add_bool(p + "expert_weights_norm", True)
    w.add_array(p + "swiglu_clamp_exp", [10.0] * nl)
    w.add_array(p + "swiglu_clamp_shexp", [10.0] * nl)
    w.add_uint32(p + "attention.indexer.head_count", ix_h)
    w.add_uint32(p + "attention.indexer.key_length", ix_d)
    w.add_uint32(p + "attention.indexer.top_k", ix_k)
    w.add_uint32(p + "attention.output_group_count", og)
    w.add_uint32(p + "attention.output_lora_rank", olr)
    arr(w, p + "attention.compress_ratios", ratios, "u32")
    w.add_float32(p + "attention.compress_rope_freq_base", 160000.0)
    w.add_uint32(p + "hyper_connection.count", hc)
    w.add_uint32(p + "hyper_connection.sinkhorn_iterations", sink_it)
    w.add_float32(p + "hyper_connection.epsilon", 1e-6)
    w.add_uint32(p + "hash_layer_count", 0)
    arr(w, p + "attention.kv_source_layers", kv_src, "u32")
    arr(w, p + "attention.indexer.source_layers", ix_src, "u32")
    w.add_int32(p + "attention.indexer.candidate_source_layer", cand)
    w.add_uint32(p + "attention.indexer.candidate_top_k_blocks", 2)
    w.add_uint32(p + "attention.indexer.candidate_block_size", 2)
    arr(w, p + "ple.layers", eng_layers, "u32")
    w.add_uint32(p + "ple.ngram_size", ngram)
    w.add_uint32(p + "ple.heads_per_ngram", eheads)
    w.add_uint32(p + "embedding_length_per_layer_input", ehd)
    arr(w, p + "ple.layer_multipliers", mult, "u64")
    arr(w, p + "ple.head_offsets", offs, "u64")
    arr(w, p + "ple.head_vocab_sizes", primes, "u64")
    w.add_uint32(p + "engram.pad_token_id", pad_id)
    arr(w, p + "engram.token_map", tmap, "u32")
    add_vocab(w, "joyai-llm")

    mat(w, "token_embd.weight", d, V, scale=1.0)
    mat(w, "output_norm.weight", d, kind="ones")
    mat(w, "output.weight", d, V)
    nrows = max(o + q for o, q in zip(offs, primes))
    mat(w, "per_layer_token_embd.weight", ehd, nrows, scale=1.0)
    for i in range(nl):
        b = f"blk.{i}."
        mat(w, b + "attn_norm.weight", d, kind="ones")
        mat(w, b + "attn_sinks.weight", nh, scale=0.5)
        mat(w, b + "attn_q_a.weight", d, qlr)
        mat(w, b + "attn_q_a_norm.weight", qlr, kind="ones")
        mat(w, b + "attn_q_b.weight", qlr, nh * hd)
        mat(w, b + "attn_kv.weight", d, hd)
        mat(w, b + "attn_kv_a_norm.weight", hd, kind="ones")
        mat(w, b + "attn_output_a.weight", nh * hd // og, olr, og)
        mat(w, b + "attn_output_b.weight", og * olr, d)
        for pre in ("hc_attn", "hc_ffn"):
            mat(w, b + pre + "_fn.weight", hc * d, mix, scale=0.05)
            mat(w, b + pre + "_base.weight", mix, scale=0.5)
            mat(w, b + pre + "_scale.weight", 3, scale=0.5)
            # keep the scales positive and away from zero so the mixes actually vary
        if i in kv_src:
            mat(w, b + "attn_compressor_kv.weight", d, hd)
            mat(w, b + "attn_compressor_norm.weight", hd, kind="ones")
            if ratios[i] > 1:
                mat(w, b + "attn_compressor_gate.weight", d, hd)
            mat(w, b + "indexer.attn_k.weight", hd, ix_d)
            mat(w, b + "indexer.k_norm.weight", ix_d, kind="ones")
        if i in ix_src:
            mat(w, b + "indexer.attn_q_b.weight", qlr, ix_h * ix_d)
            mat(w, b + "indexer.proj.weight", d, ix_h)
        if i in eng_layers:
            mat(w, b + "engram_kv.weight", cols * ehd, d * (hc + 1))
            mat(w, b + "engram_gate.weight", d, hc, scale=1.0)
        mat(w, b + "ffn_gate_inp.weight", d, ne, scale=1.0)
        mat(w, b + "exp_probs_b.bias", ne, scale=0.3)
        mat(w, b + "ffn_norm.weight", d, kind="ones")
        mat(w, b + "ffn_gate_exps.weight", d, ffe, ne)
        mat(w, b + "ffn_down_exps.weight", ffe, d, ne)
        mat(w, b + "ffn_up_exps.weight", d, ffe, ne)
        mat(w, b + "ffn_gate_shexp.weight", d, ffe)
        mat(w, b + "ffn_down_shexp.weight", ffe, d)
        mat(w, b + "ffn_up_shexp.weight", d, ffe)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def kimi_k31():
    d, nl, nh = 128, 6, 4
    khd, conv = 32, 4                      # KDA: head dim, causal conv kernel
    di = nh * khd
    qlr, kvr, hk, hv, rd = 64, 64, 48, 32, 16   # MLA: q/kv latent ranks, head dims, rope part (unused: nope MLA)
    nope = hk - rd
    ff, ne, nu, ffe, lat, nsh, lead = 128, 8, 2, 64, 64, 1, 1
    ix_h, ix_d, ix_k = 8, 32, 4
    res = 2
    is_kda = [True, True, True, False, True, False]
    w = gguf.GGUFWriter(a.out, "kimi-k31")
    p = "kimi-k31."
    w.add_name("tiny-kimi-k31")
    w.add_uint32(p + "block_count", nl)
    w.add_uint32(p + "context_length", 4096)
    w.add_uint32(p + "embedding_length", d)
    w.add_uint32(p + "feed_forward_length", ff)
    w.add_uint32(p + "attention.head_count", nh)
    arr(w, p + "attention.head_count_kv", [0 if k else 1 for k in is_kda])
    w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-5)
    w.add_uint32(p + "expert_count", ne)
    w.add_uint32(p + "expert_used_count", nu)
    w.add_uint32(p + "expert_group_used_count", 1)
    w.add_uint32(p + "expert_gating_func", 2)
    w.add_uint32(p + "vocab_size", V)
    w.add_uint32(p + "ssm.conv_kernel", conv)
    w.add_uint32(p + "kda.head_dim", khd)
    w.add_float32(p + "kda.gate_lower_bound", -5.0)
    w.add_uint32(p + "attention.q_lora_rank", qlr)
    w.add_uint32(p + "attention.kv_lora_rank", kvr)
    w.add_uint32(p + "rope.dimension_count", rd)
    w.add_uint32(p + "attention.key_length", kvr + rd)
    w.add_uint32(p + "attention.value_length", kvr)
    w.add_uint32(p + "attention.key_length_mla", hk)
    w.add_uint32(p + "attention.value_length_mla", hv)
    w.add_uint32(p + "expert_feed_forward_length", ffe)
    w.add_uint32(p + "expert_shared_count", nsh)
    w.add_uint32(p + "leading_dense_block_count", lead)
    w.add_float32(p + "expert_weights_scale", 1.0)
    w.add_bool(p + "expert_weights_norm", True)
    w.add_uint32(p + "expert_latent_length", lat)
    w.add_float32(p + "activation.situ_beta", 4.0)
    w.add_float32(p + "activation.situ_linear_beta", 25.0)
    w.add_uint32(p + "attn_res.block_size", res)
    w.add_uint32(p + "attention.indexer.head_count", ix_h)
    w.add_uint32(p + "attention.indexer.key_length", ix_d)
    w.add_uint32(p + "attention.indexer.top_k", ix_k)
    add_vocab(w, "kimi-k2")

    mat(w, "token_embd.weight", d, V, scale=1.0)
    mat(w, "output_norm.weight", d, kind="ones")
    mat(w, "output.weight", d, V)
    mat(w, "output_res_score.weight", d, scale=1.0)
    for i in range(nl):
        b = f"blk.{i}."
        mat(w, b + "attn_norm.weight", d, kind="ones")
        mat(w, b + "ffn_norm.weight", d, kind="ones")
        mat(w, b + "attn_res_score.weight", d, scale=1.0)
        mat(w, b + "ffn_res_score.weight", d, scale=1.0)
        if is_kda[i]:
            for n in ("q", "k", "v"):
                mat(w, b + f"attn_{n}.weight", d, di)
                mat(w, b + f"ssm_conv1d_{n}.weight", conv, 1, di, scale=0.5)
            mat(w, b + "ssm_f_a.weight", d, khd)
            mat(w, b + "ssm_f_b.weight", khd, di)
            mat(w, b + "ssm_beta.weight", d, nh)
            w.add_tensor(b + "ssm_a", -np.exp(rng.normal(0.0, 0.5, size=(nh,))).astype(np.float32))
            mat(w, b + "ssm_dt.bias", di, scale=0.5)
            mat(w, b + "ssm_g.weight", d, di)
            mat(w, b + "ssm_norm.weight", khd, kind="ones")
            mat(w, b + "attn_output.weight", di, d)
        else:
            mat(w, b + "attn_q_a_norm.weight", qlr, kind="ones")
            mat(w, b + "attn_kv_a_norm.weight", kvr, kind="ones")
            mat(w, b + "attn_q_a.weight", d, qlr)
            mat(w, b + "attn_q_b.weight", qlr, nh * hk)
            mat(w, b + "attn_kv_a_mqa.weight", d, kvr + rd)
            mat(w, b + "attn_k_b.weight", nope, kvr, nh)
            mat(w, b + "attn_v_b.weight", kvr, hv, nh)
            mat(w, b + "attn_gate.weight", d, nh * hv)
            mat(w, b + "indexer.attn_q_b.weight", qlr, ix_h * ix_d)
            mat(w, b + "indexer.attn_k.weight", d, ix_d)
            mat(w, b + "indexer.k_norm.weight", ix_d, kind="ones")
            mat(w, b + "indexer.k_norm.bias", ix_d, scale=0.1)
            mat(w, b + "indexer.proj.weight", d, ix_h, scale=1.0)
            mat(w, b + "attn_output.weight", nh * hv, d)
        if i < lead:
            mat(w, b + "ffn_gate.weight", d, ff)
            mat(w, b + "ffn_down.weight", ff, d)
            mat(w, b + "ffn_up.weight", d, ff)
        else:
            mat(w, b + "ffn_gate_inp.weight", d, ne, scale=1.0)
            mat(w, b + "exp_probs_b.bias", ne, scale=0.3)
            mat(w, b + "ffn_gate_exps.weight", lat, ffe, ne)
            mat(w, b + "ffn_down_exps.weight", ffe, lat, ne)
            mat(w, b + "ffn_up_exps.weight", lat, ffe, ne)
            mat(w, b + "ffn_routed_down.weight", d, lat)
            mat(w, b + "ffn_routed_up.weight", lat, d)
            mat(w, b + "ffn_routed_norm.weight", lat, kind="ones")
            mat(w, b + "ffn_gate_shexp.weight", d, ffe * nsh)
            mat(w, b + "ffn_down_shexp.weight", ffe * nsh, d)
            mat(w, b + "ffn_up_shexp.weight", d, ffe * nsh)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def muse_glimmer():
    d, nl, nh, nkv, hd, ff, win = 256, 8, 8, 2, 32, 512, 4  # multiples of 256, so Q4_K applies everywhere

    w = gguf.GGUFWriter(a.out, "muse-glimmer")
    p = "muse-glimmer."
    w.add_name("tiny-muse-glimmer")
    w.add_uint32(p + "block_count", nl)
    w.add_uint32(p + "context_length", 4096)
    w.add_uint32(p + "embedding_length", d)
    w.add_uint32(p + "feed_forward_length", ff)
    w.add_uint32(p + "attention.head_count", nh)
    w.add_uint32(p + "attention.head_count_kv", nkv)
    w.add_float32(p + "rope.freq_base", 500000.0)
    w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-5)
    w.add_uint32(p + "attention.key_length", hd)
    w.add_uint32(p + "attention.value_length", hd)
    w.add_float32(p + "final_logit_softcapping", 3.0)  # low enough to bite on random weights
    w.add_float32(p + "logit_scale", 0.5)
    w.add_uint32(p + "attention.sliding_window", win)
    w.add_array(p + "attention.sliding_window_pattern", [i % 4 != 3 for i in range(nl)])
    add_vocab(w, "llama4")

    mat(w, "token_embd.weight", d, V, scale=1.0)
    mat(w, "output_norm.weight", d, kind="norm")
    mat(w, "output.weight", d, V)
    for i in range(nl):
        b = f"blk.{i}."
        for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            mat(w, b + n + ".weight", d, kind="norm")
        mat(w, b + "attn_q.weight", d, nh * hd)
        mat(w, b + "attn_k.weight", d, nkv * hd)
        mat(w, b + "attn_v.weight", d, nkv * hd)
        mat(w, b + "attn_gate.weight", d, nh * hd, scale=0.2)
        mat(w, b + "attn_output.weight", nh * hd, d)
        mat(w, b + "attn_q_norm.weight", hd, kind="norm")
        mat(w, b + "attn_k_norm.weight", hd, kind="norm")
        mat(w, b + "ffn_gate.weight", d, ff)
        mat(w, b + "ffn_up.weight", d, ff)
        mat(w, b + "ffn_down.weight", ff, d)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def qwen4exp():
    d, nl, nh, nkv, hd, rd, hc, lr = 128, 8, 4, 2, 32, 16, 4, 32  # 4 PLE heads of 32 = d, so IQ4_NL applies
    khd, nk, nv, conv = 16, 4, 8, 4
    ne, nu, ffe, ffs = 8, 3, 32, 32
    ix_h, ix_d, ix_k, ratio = 2, 32, 8, 4  # a budget of two blocks: the indexer selects from position 11 on
    ple_layer, ngram, per, ple_dim, kern = 1, 3, 2, 32, 4
    primes = [67, 71, 73, 79]
    offs = np.concatenate([[0], np.cumsum(primes)[:-1]]).tolist()
    cd, vd = 2 * nk * khd + nv * khd, nv * khd
    recr = [(i + 1) % 4 != 0 for i in range(nl)]

    w = gguf.GGUFWriter(a.out, "qwen4exp")
    p = "qwen4exp."
    w.add_name("tiny-qwen4")
    w.add_uint32(p + "block_count", nl)
    w.add_uint32(p + "context_length", 4096)
    w.add_uint32(p + "embedding_length", d)
    w.add_uint32(p + "attention.head_count", nh)
    w.add_uint32(p + "attention.head_count_kv", nkv)
    w.add_uint32(p + "attention.key_length", hd)
    w.add_uint32(p + "attention.value_length", hd)
    arr(w, p + "rope.dimension_sections", [3, 3, 2, 0])
    w.add_uint32(p + "rope.dimension_count", rd)
    w.add_float32(p + "rope.freq_base", 10000.0)
    w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32(p + "expert_count", ne)
    w.add_uint32(p + "expert_used_count", nu)
    w.add_uint32(p + "expert_feed_forward_length", ffe)
    w.add_uint32(p + "expert_shared_feed_forward_length", ffs)
    w.add_uint32(p + "ssm.conv_kernel", conv)
    w.add_uint32(p + "ssm.state_size", khd)
    w.add_uint32(p + "ssm.group_count", nk)
    w.add_uint32(p + "ssm.time_step_rank", nv)
    w.add_uint32(p + "ssm.inner_size", vd)
    w.add_array(p + "attention.recurrent_layers", recr)
    w.add_uint32(p + "hyper_connection.count", hc)
    w.add_uint32(p + "hyper_connection.low_rank", lr)
    w.add_uint32(p + "attention.indexer.head_count", ix_h)
    w.add_uint32(p + "attention.indexer.key_length", ix_d)
    w.add_uint32(p + "attention.indexer.top_k", ix_k)
    arr(w, p + "attention.compress_ratios", [0 if r else ratio for r in recr])
    arr(w, p + "ple.layers", [ple_layer])
    w.add_uint32(p + "ple.ngram_size", ngram)
    w.add_uint32(p + "ple.heads_per_ngram", per)
    w.add_uint32(p + "ple.conv_kernel", kern)
    w.add_uint32(p + "ple.eos_token_id", 1)
    w.add_uint32(p + "embedding_length_per_layer_input", ple_dim)
    arr(w, p + "ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071], "u64")
    arr(w, p + "ple.head_offsets", offs, "u64")
    arr(w, p + "ple.head_vocab_sizes", primes, "u64")
    add_vocab(w, "qwen4")

    mat(w, "token_embd.weight", d, V, scale=1.0)
    mat(w, "per_layer_token_embd.weight", ple_dim, sum(primes), scale=1.0)
    mat(w, "output.weight", d, V)

    def mixer(pre, merged, inject):
        mat(w, pre + "_norm.weight", d * hc, kind="norm")
        if inject and merged:
            mat(w, pre + "_down_inject.weight", d * hc, lr + hc)
        else:
            mat(w, pre + "_down.weight", d * hc, lr)
            if inject:
                mat(w, pre + "_inject.weight", d * hc, hc)
        mat(w, pre + "_up.weight", lr, d * hc)

    mixer("output_hc", False, False)
    for i in range(nl):
        b = f"blk.{i}."
        merged = i % 3 != 2  # both layouts the converter may write
        mixer(b + "hc_attn", merged, True)
        mixer(b + "hc_ffn", not merged, True)
        if recr[i]:
            if merged:
                mat(w, b + "attn_qkv_gate.weight", d, cd + vd)
                mat(w, b + "ssm_beta_alpha.weight", d, 2 * nv)
            else:
                mat(w, b + "attn_qkv.weight", d, cd)
                mat(w, b + "attn_gate.weight", d, vd)
                mat(w, b + "ssm_beta.weight", d, nv)
                mat(w, b + "ssm_alpha.weight", d, nv)
            mat(w, b + "ssm_conv1d.weight", conv, cd, scale=0.6)
            mat(w, b + "ssm_dt.bias", nv, scale=1.0)
            w.add_tensor(b + "ssm_a", -np.exp(rng.standard_normal(nv) - 1.0).astype(np.float32))
            mat(w, b + "ssm_norm.weight", khd, kind="norm")
            mat(w, b + "ssm_out.weight", vd, d)
        else:
            mat(w, b + "attn_q.weight", d, nh * 2 * hd)
            mat(w, b + "attn_k.weight", d, nkv * hd)
            mat(w, b + "attn_v.weight", d, nkv * hd)
            mat(w, b + "attn_q_norm.weight", hd, kind="norm")
            mat(w, b + "attn_k_norm.weight", hd, kind="norm")
            mat(w, b + "attn_output.weight", nh * hd, d)
            mat(w, b + "indexer.q_proj.weight", d, ix_h * ix_d)
            mat(w, b + "indexer.k_proj.weight", d, ix_d)
            mat(w, b + "indexer.q_norm.weight", ix_d, kind="norm")
            mat(w, b + "indexer.k_norm.weight", ix_d, kind="norm")
        if i == ple_layer:
            mat(w, b + "ple_key.weight", d, d * hc)
            mat(w, b + "ple_value.weight", d, d)
            for n in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                mat(w, b + n + ".weight", d * hc, kind="norm")
            mat(w, b + "ple_conv1d.weight", kern, d * hc, scale=0.5)
        mat(w, b + "ffn_gate_inp.weight", d, ne, scale=1.0)
        mat(w, b + "ffn_gate_exps.weight", d, ffe, ne)
        mat(w, b + "ffn_up_exps.weight", d, ffe, ne)
        mat(w, b + "ffn_down_exps.weight", ffe, d, ne)
        mat(w, b + "ffn_gate_inp_shexp.weight", d)
        mat(w, b + "ffn_gate_shexp.weight", d, ffs)
        mat(w, b + "ffn_up_shexp.weight", d, ffs)
        mat(w, b + "ffn_down_shexp.weight", ffs, d)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def mxfp4(w, name, *ne, scale):
    """Random MXFP4 blocks (an E8M0 exponent and 32 4-bit codes), as the converter stores experts."""
    rows = tuple(reversed(ne[1:]))
    e = 128 + int(round(np.log2(scale / 6)))  # the codes' doubled values have an rms of about 6
    x = rng.integers(0, 256, size=rows + (ne[0] // 32, 17), dtype=np.uint8)
    x[..., 0] = e
    w.add_tensor(name, x.reshape(rows + (-1,)), raw_dtype=gguf.GGMLQuantizationType.MXFP4)


def bf16(w, name, x):
    """The top halves of the F32 bit patterns."""
    half = (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    w.add_tensor(name, half.view(np.uint8), raw_dtype=gguf.GGMLQuantizationType.BF16)


def nemochonk():
    d, nh, hd, ne, nu, ffe, lat, ff = 128, 4, 32, 8, 3, 64, 64, 64
    h, ds, conv, r = 4, 128, 4, 3                  # linear-attention heads; llama.cpp insists on a 128 state
    ix_h, ix_d, ix_k = 4, 32, 6                    # the indexer selects from position 6 on
    # six trunk layers and an MTP block that must be ignored: linear or attention, then what follows it
    kinds = [("M", "-"), ("M", ""), ("M", "E"), ("*", "E"), ("M", "E"), ("*", "-"), ("*", "E")]
    nl = len(kinds) - 1
    vd = 64 * h
    cd = h * (ds + r * (ds + 64))

    wr = gguf.GGUFWriter(a.out, "nemochonk")
    p = "nemochonk."
    wr.add_name("tiny-mistral5")
    wr.add_uint32(p + "block_count", len(kinds))
    wr.add_uint32(p + "nextn_predict_layers", 1)
    wr.add_uint32(p + "context_length", 4096)
    wr.add_uint32(p + "embedding_length", d)
    arr(wr, p + "feed_forward_length", [ff if f == "-" else 0 for _, f in kinds])
    arr(wr, p + "expert_feed_forward_length", [ffe if f == "E" else 0 for _, f in kinds])
    wr.add_uint32(p + "attention.head_count", nh)
    arr(wr, p + "attention.head_count_kv", [0 if m == "M" else 1 for m, _ in kinds])
    wr.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-5)
    wr.add_float32(p + "attention.layer_norm_epsilon", 1e-6)
    wr.add_uint32(p + "attention.key_length", hd)
    wr.add_uint32(p + "attention.value_length", hd)
    wr.add_uint32(p + "expert_count", ne)
    wr.add_uint32(p + "expert_used_count", nu)
    wr.add_uint32(p + "expert_shared_count", 1)
    wr.add_float32(p + "expert_weights_scale", 3.16)
    wr.add_bool(p + "expert_weights_norm", True)
    wr.add_uint32(p + "expert_gating_func", 2)  # sigmoid
    wr.add_uint32(p + "moe_latent_size", lat)
    wr.add_uint32(p + "attention.indexer.head_count", ix_h)
    wr.add_uint32(p + "attention.indexer.key_length", ix_d)
    wr.add_uint32(p + "attention.indexer.top_k", ix_k)
    wr.add_uint32(p + "ssm.conv_kernel", conv)
    wr.add_uint32(p + "ssm.group_count", h)
    wr.add_uint32(p + "ssm.state_size", ds)
    wr.add_uint32(p + "ssm.time_step_rank", h)
    wr.add_uint32(p + "ssm.inner_size", vd)
    if a.flash:
        wr.add_float32(p + "ssm.decay_min", -0.5)
    wr.add_string(p + "router_bias_space", "logit" if a.flash else "score")
    wr.add_uint32(p + "hyper_connection.count", 3)
    add_vocab(wr, "tekken-num3")

    def vec(name, x):
        wr.add_tensor(name, np.asarray(x, dtype=np.float32))

    def streams(pre, what):  # read weights, mixing matrix (not diagonal, so its orientation shows), write weights
        vec(pre + what + "_read.weight", rng.uniform(0.2, 1.0, 3))
        bf16(wr, pre + what + "_mix.weight", 0.5 * np.eye(3) + 0.2 * rng.uniform(0, 1, (3, 3)))
        vec(pre + what + "_write.weight", rng.uniform(0.2, 1.5, 3))

    mat(wr, "token_embd.weight", d, V, scale=1.0)
    mat(wr, "output_norm.weight", d, kind="norm")
    mat(wr, "output.weight", d, V)
    vec("hc_head_read.weight", rng.uniform(0.2, 1.0, 3))
    for i, (mixer, fnn) in enumerate(kinds):
        b = f"blk.{i}."
        draft = i == nl
        mat(wr, b + "attn_norm.weight", d, kind="norm")
        if draft:
            mat(wr, b + "nextn.eh_proj.weight", 2 * d, d)
            for n in ("enorm", "hnorm", "shared_head_norm"):
                mat(wr, b + f"nextn.{n}.weight", d, kind="norm")
        else:
            streams(b, "hc_attn")
        if mixer == "M":
            mat(wr, b + "attn_q.weight", d, ds * h)
            mat(wr, b + "attn_k.weight", d, ds * h * r)
            mat(wr, b + "attn_v.weight", d, vd * r)
            mat(wr, b + "attn_output.weight", vd, d)
            mat(wr, b + "attn_gate.weight", d, vd)
            mat(wr, b + "ssm_conv1d.weight", conv, cd, scale=0.6)
            mat(wr, b + "ssm_alpha.weight", d, h)
            mat(wr, b + "ssm_beta.weight", d, h * r)
            vec(b + "ssm_a.weight", -np.exp(rng.standard_normal(h) - 1.0))
            mat(wr, b + "ssm_dt.bias", h, scale=1.0)
            mat(wr, b + "ssm_norm.weight", vd, kind="norm")
        else:
            mat(wr, b + "attn_q.weight", d, hd * nh)
            mat(wr, b + "attn_k.weight", d, hd)
            mat(wr, b + "attn_v.weight", d, hd)
            mat(wr, b + "attn_output.weight", hd * nh, d)
            mat(wr, b + "indexer.q_norm.weight", d, kind="norm")
            mat(wr, b + "indexer.q_norm.bias", d, scale=0.1)
            mat(wr, b + "indexer.k_norm.weight", ix_d, kind="norm")
            mat(wr, b + "indexer.k_norm.bias", ix_d, scale=0.1)
            mat(wr, b + "indexer.attn_q_b.weight", d, ix_d * ix_h)
            mat(wr, b + "indexer.attn_k.weight", d, ix_d)
            bf16(wr, b + "indexer.proj.weight", 0.3 * rng.standard_normal((ix_h, d)))
        if not fnn:
            continue
        mat(wr, b + "ffn_norm.weight", d, kind="norm")
        if not draft:
            streams(b, "hc_ffn")
        if fnn == "-":
            mat(wr, b + "ffn_up.weight", d, ff)
            mat(wr, b + "ffn_down.weight", ff, d)
            continue
        if not draft:
            vec(b + "hc_moe_read.weight", rng.uniform(0.2, 1.0, 3))
        mat(wr, b + "ffn_pre_exp_norm.weight", d, kind="norm")
        mat(wr, b + "ffn_gate_inp.weight", d, ne, scale=1.0)
        mat(wr, b + "exp_probs_b.bias", ne, scale=0.4)
        mat(wr, b + "ffn_latent_down.weight", d, lat)
        mat(wr, b + "ffn_latent_up.weight", lat, d)
        mat(wr, b + "ffn_routed_norm.weight", lat, kind="norm")
        mxfp4(wr, b + "ffn_up_exps.weight", lat, ffe, ne, scale=1.0 / np.sqrt(lat))
        mxfp4(wr, b + "ffn_down_exps.weight", ffe, lat, ne, scale=1.0 / np.sqrt(ffe))
        mat(wr, b + "ffn_up_shexp.weight", d, ffe)
        mat(wr, b + "ffn_down_shexp.weight", ffe, d)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()


{"nemochonk": nemochonk, "deepseek41": deepseek41, "kimi-k31": kimi_k31, "muse-glimmer": muse_glimmer, "qwen4exp": qwen4exp}[a.arch]()
print("wrote", a.out)
