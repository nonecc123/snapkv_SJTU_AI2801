"""
评测脚本：在 wikitext 和 pg-19 数据集上评测 Baseline 和 3 种 KV Cache 压缩算法。
指标：PPL, TTFT, TPOT, Throughput, FLOPs

压缩原理：
  KV Cache 压缩通过 register_forward_hook（后钩子）实现。
  hook 在每层 attention forward 完成后触发，压缩该层的 cache。
  压缩不影响当前 forward pass 的 logits，只影响后续 forward pass。
  因此 PPL 计算必须分两步：prefill 建压缩 cache → 用压缩 cache 逐 token 解码。
"""

import argparse
import gc
import json
import math
import os
import random
import time
import torch
import numpy as np
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import sys
sys.path.insert(0, os.path.dirname(__file__))

from presses import KnormPress, SnapKVPress, PyramidKVPress


# ============================================================
# 配置
# ============================================================
MODEL_ID = "EleutherAI/pythia-70m"
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

COMPRESSION_RATIOS = [0.25, 0.5, 0.75]
MAX_NEW_TOKENS = 128


# ============================================================
# 可复现性
# ============================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ============================================================
# FLOPs 估算
# ============================================================
def estimate_flops(num_layers, num_heads, head_size, seq_len, num_tokens_generated):
    hidden_size = num_heads * head_size
    ffn_size = 4 * hidden_size

    prefill_flops_per_layer = (
        6 * hidden_size * hidden_size * seq_len
        + 4 * num_heads * seq_len * seq_len * head_size
        + 8 * hidden_size * ffn_size * seq_len
    )
    prefill_flops = prefill_flops_per_layer * num_layers

    decode_flops_per_token_per_layer = (
        6 * hidden_size * hidden_size
        + 4 * num_heads * seq_len * head_size
        + 8 * hidden_size * ffn_size
    )
    decode_flops = decode_flops_per_token_per_layer * num_layers * num_tokens_generated

    return prefill_flops + decode_flops


def estimate_compressed_flops(num_layers, num_heads, head_size, original_seq_len, compressed_seq_len, num_tokens_generated):
    hidden_size = num_heads * head_size
    ffn_size = 4 * hidden_size

    # Prefill 仍处理原始长度（压缩发生在 prefill 之后）
    prefill_flops_per_layer = (
        6 * hidden_size * hidden_size * original_seq_len
        + 4 * num_heads * original_seq_len * original_seq_len * head_size
        + 8 * hidden_size * ffn_size * original_seq_len
    )
    prefill_flops = prefill_flops_per_layer * num_layers

    # Decode 使用压缩后的 cache 长度
    decode_flops_per_token_per_layer = (
        6 * hidden_size * hidden_size
        + 4 * num_heads * compressed_seq_len * head_size
        + 8 * hidden_size * ffn_size
    )
    decode_flops = decode_flops_per_token_per_layer * num_layers * num_tokens_generated

    return prefill_flops + decode_flops


def estimate_flops_from_cache_lengths(num_heads, head_size, original_seq_len, cache_lengths, num_tokens_generated):
    """按每层实际 cache 长度估算 FLOPs，适用于 PyramidKV 这类分层预算。"""
    hidden_size = num_heads * head_size
    ffn_size = 4 * hidden_size

    total_flops = 0
    for cache_len in cache_lengths:
        prefill_flops = (
            6 * hidden_size * hidden_size * original_seq_len
            + 4 * num_heads * original_seq_len * original_seq_len * head_size
            + 8 * hidden_size * ffn_size * original_seq_len
        )
        decode_flops = 0
        for i in range(num_tokens_generated):
            decode_cache_len = cache_len + i
            decode_flops += (
                6 * hidden_size * hidden_size
                + 4 * num_heads * decode_cache_len * head_size
                + 8 * hidden_size * ffn_size
            )
        total_flops += prefill_flops + decode_flops

    return total_flops


def get_cache_layer_lengths(cache) -> list[int]:
    """返回每层 KV cache 的当前序列长度。"""
    lengths = []
    for layer in cache.layers:
        if getattr(layer, "keys", None) is not None and layer.keys.numel() > 0:
            lengths.append(layer.keys.shape[2])
    return lengths


# ============================================================
# PPL 计算
# ============================================================
def compute_ppl_baseline(model, input_ids: torch.Tensor, device: torch.device):
    """
    Baseline PPL：不压缩 KV Cache，使用与压缩方法一致的 prefill/decode 路径。

    划分：context = 前 50% tokens（与压缩方法一致），target = 后 50% tokens。
    使用逐 token decode 可以避免 fp16 下“一次完整 forward”和“cache decode”
    两条路径的数值差异影响 Baseline 与压缩方法的比较。
    """
    seq_len = input_ids.shape[1]
    if seq_len <= 4:
        return float("inf")

    context_len = seq_len // 2
    trg_len = seq_len - context_len
    context_ids = input_ids[:, :context_len]

    nlls = []
    with torch.no_grad():
        cache = DynamicCache()
        outputs = model(context_ids, past_key_values=cache)

        log_probs = torch.log_softmax(outputs.logits[0, -1], dim=-1)
        first_target_log_prob = log_probs[input_ids[0, context_len]].item()
        nlls.append(-first_target_log_prob)

        for i in range(trg_len - 1):
            t = context_len + i
            token = input_ids[:, t:t+1]
            pos = torch.tensor([[t]], device=device)
            outputs = model(token, past_key_values=cache, position_ids=pos)
            log_probs = torch.log_softmax(outputs.logits[0, -1], dim=-1)
            token_log_prob = log_probs[input_ids[0, t + 1]].item()
            nlls.append(-token_log_prob)

    return math.exp(sum(nlls) / len(nlls))


def compute_ppl_with_press(model, input_ids: torch.Tensor, press, device: torch.device):
    """
    压缩 PPL：prefill context 压缩 cache → decode target 用压缩 cache。

    压缩通过 forward hook（后钩子）实现，不影响当前 forward pass 的 logits。
    因此必须分两步：
      1. Prefill context（hook 压缩 cache，logits 丢弃）
      2. 逐 token decode target（用压缩 cache 计算 log-prob）

    划分与 Baseline 一致：context = 前 50%，target = 后 50%。
    """
    seq_len = input_ids.shape[1]
    if seq_len <= 4:
        return float("inf")

    context_len = seq_len // 2
    trg_len = seq_len - context_len

    context_ids = input_ids[:, :context_len]

    nlls = []
    with torch.no_grad():
        cache = DynamicCache()

        # Phase 1: Prefill context（hook 在此阶段压缩 cache）
        with press(model):
            outputs = model(context_ids, past_key_values=cache)

        # context 最后一个位置的 logits 预测 target 的第一个 token。
        log_probs = torch.log_softmax(outputs.logits[0, -1], dim=-1)
        first_target_log_prob = log_probs[input_ids[0, context_len]].item()
        nlls.append(-first_target_log_prob)

        # Phase 2: 逐 token decode target
        for i in range(trg_len - 1):
            t = context_len + i  # 当前 token 在 input_ids 中的位置
            token = input_ids[:, t:t+1]
            pos = torch.tensor([[t]], device=device)

            outputs = model(token, past_key_values=cache, position_ids=pos)

            # logits[0, -1] 预测的是 token[t+1]
            if t + 1 < seq_len:
                log_probs = torch.log_softmax(outputs.logits[0, -1], dim=-1)
                token_log_prob = log_probs[input_ids[0, t + 1]].item()
                nlls.append(-token_log_prob)

    if len(nlls) == 0:
        return float("inf")

    return math.exp(sum(nlls) / len(nlls))


# ============================================================
# 速度指标
# ============================================================
def measure_speed_metrics(model, tokenizer, text: str, press, device: torch.device,
                          max_new_tokens: int = 128, max_context_length: int = 1024):
    """测量 TTFT, TPOT, Throughput"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_context_length)
    input_ids = inputs.input_ids.to(device)
    context_len = input_ids.shape[1]

    # Warmup（不计时）
    with torch.no_grad():
        warmup_len = min(64, context_len)
        if press and hasattr(press, 'window_size'):
            warmup_len = max(warmup_len, press.window_size + 1)
            warmup_len = min(warmup_len, context_len)
        if press:
            cache = DynamicCache()
            with press(model):
                model(input_ids[:, :warmup_len], past_key_values=cache)
        else:
            cache = DynamicCache()
            model(input_ids[:, :warmup_len], past_key_values=cache)
    clear_gpu()

    # === 正式测量 ===
    if press:
        # Prefill with compression
        cache = DynamicCache()
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_prefill_start = time.perf_counter()
        with torch.no_grad():
            with press(model):
                outputs = model(input_ids, past_key_values=cache)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_prefill_end = time.perf_counter()

        ttft = t_prefill_end - t_prefill_start
        compressed_seq_lens_per_layer = get_cache_layer_lengths(cache)
        compressed_seq_len = (
            sum(compressed_seq_lens_per_layer) / len(compressed_seq_lens_per_layer)
            if compressed_seq_lens_per_layer else cache.get_seq_length()
        )

        # Prefill 的最后一个 logits 就是第一个生成 token 的分布；
        # cache 已经在 hook 中压缩，可直接用于后续 decode。
        next_token = outputs.logits[0, -1].argmax().unsqueeze(0).unsqueeze(0)
        generated_ids = [next_token.item()]

        t_decode_start = time.perf_counter()
        for i in range(max_new_tokens - 1):
            with torch.no_grad():
                outputs = model(next_token, past_key_values=cache,
                                position_ids=torch.tensor([[context_len + i]], device=device))
            next_token = outputs.logits[0, -1].argmax().unsqueeze(0).unsqueeze(0)
            generated_ids.append(next_token.item())
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_decode_end = time.perf_counter()

    else:
        # Baseline: Prefill + Decode，无压缩
        cache = DynamicCache()
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_prefill_start = time.perf_counter()
        with torch.no_grad():
            outputs = model(input_ids, past_key_values=cache)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_prefill_end = time.perf_counter()

        ttft = t_prefill_end - t_prefill_start
        compressed_seq_len = context_len
        compressed_seq_lens_per_layer = [context_len] * model.config.num_hidden_layers

        next_token = outputs.logits[0, -1].argmax().unsqueeze(0).unsqueeze(0)
        generated_ids = [next_token.item()]

        t_decode_start = time.perf_counter()
        for i in range(max_new_tokens - 1):
            with torch.no_grad():
                outputs = model(next_token, past_key_values=cache,
                                position_ids=torch.tensor([[context_len + i]], device=device))
            next_token = outputs.logits[0, -1].argmax().unsqueeze(0).unsqueeze(0)
            generated_ids.append(next_token.item())
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_decode_end = time.perf_counter()

    num_generated = len(generated_ids)
    decode_time = t_decode_end - t_decode_start
    decode_steps = max(num_generated - 1, 0)
    tpot = decode_time / decode_steps if decode_steps > 0 else 0.0
    throughput = num_generated / (ttft + decode_time) if (ttft + decode_time) > 0 else 0

    return {
        "ttft": ttft,
        "tpot": tpot,
        "throughput": throughput,
        "num_generated": num_generated,
        "compressed_seq_len": compressed_seq_len,
        "compressed_seq_lens_per_layer": compressed_seq_lens_per_layer,
        "context_len": context_len,
    }


# ============================================================
# 主评测
# ============================================================
def evaluate_method(model, tokenizer, texts: list[str], method_name: str, press,
                    device: torch.device, max_new_tokens: int = 128, max_context_length: int = 1024):
    results = {
        "method": method_name,
        "ppl_values": [],
        "ttft_values": [],
        "tpot_values": [],
        "throughput_values": [],
        "flops_values": [],
        "compressed_seq_lens": [],
    }

    config = model.config
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    head_size = config.hidden_size // num_heads

    for i, text in enumerate(texts):
        if not text.strip():
            continue

        print(f"  [{method_name}] 样本 {i+1}/{len(texts)}...", end=" ", flush=True)

        encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_context_length)
        input_ids = encodings.input_ids.to(device)

        # PPL
        if press:
            ppl = compute_ppl_with_press(model, input_ids, press, device)
        else:
            ppl = compute_ppl_baseline(model, input_ids, device)
        results["ppl_values"].append(ppl)

        # 速度
        speed = measure_speed_metrics(model, tokenizer, text, press, device,
                                      max_new_tokens=max_new_tokens,
                                      max_context_length=max_context_length)
        results["ttft_values"].append(speed["ttft"])
        results["tpot_values"].append(speed["tpot"])
        results["throughput_values"].append(speed["throughput"])
        results["compressed_seq_lens"].append(speed["compressed_seq_len"])

        # FLOPs
        flops = estimate_flops_from_cache_lengths(
            num_heads, head_size,
            speed["context_len"],
            speed["compressed_seq_lens_per_layer"],
            speed["num_generated"],
        )
        results["flops_values"].append(flops)

        print(f"PPL={ppl:.2f}, TTFT={speed['ttft']*1000:.1f}ms, TPOT={speed['tpot']*1000:.1f}ms, "
              f"Throughput={speed['throughput']:.1f}tok/s, Compressed={speed['compressed_seq_len']}")

        clear_gpu()

    return results


def aggregate_results(results_list: list[dict]) -> dict:
    agg = {}
    for key in ["ppl_values", "ttft_values", "tpot_values", "throughput_values", "flops_values", "compressed_seq_lens"]:
        values = [v for r in results_list for v in r[key]]
        if values:
            agg[f"mean_{key}"] = sum(values) / len(values)
        else:
            agg[f"mean_{key}"] = float("nan")
    return agg


def format_markdown_table(all_results: dict, dataset_name: str) -> str:
    """生成带颜色标注的 Markdown 表格。绿色=最优，红色=最差。"""
    lines = []
    lines.append(f"\n### 数据集: {dataset_name}\n")
    lines.append("| 方法 | 压缩比 | PPL | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | FLOPs (G) | 压缩后长度 |")
    lines.append("|------|--------|-----|-----------|-----------|-------------------|-----------|-----------|")

    baseline = all_results.get("Baseline", {})
    bl_ppl = baseline.get("mean_ppl_values", 0)
    bl_ttft = baseline.get("mean_ttft_values", 0) * 1000
    bl_tpot = baseline.get("mean_tpot_values", 0) * 1000
    bl_throughput = baseline.get("mean_throughput_values", 0)
    bl_flops = baseline.get("mean_flops_values", 0) / 1e9

    # 所有方法都参与比较，包括 Baseline。
    # 物理意义：
    #   PPL / TTFT / TPOT / FLOPs 越小越好；
    #   Throughput 越大越好。
    metric_values = {}
    for name, res in all_results.items():
        metric_values[name] = {
            "ppl": res.get("mean_ppl_values", float("nan")),
            "ttft": res.get("mean_ttft_values", float("nan")) * 1000,
            "tpot": res.get("mean_tpot_values", float("nan")) * 1000,
            "throughput": res.get("mean_throughput_values", float("nan")),
            "flops": res.get("mean_flops_values", float("nan")) / 1e9,
        }

    directions = {
        "ppl": "low",
        "ttft": "low",
        "tpot": "low",
        "throughput": "high",
        "flops": "low",
    }

    def finite_values(key: str) -> list[float]:
        return [
            values[key]
            for values in metric_values.values()
            if math.isfinite(values[key])
        ]

    best_values = {}
    worst_values = {}
    should_color = len(all_results) > 1
    for key, direction in directions.items():
        vals = finite_values(key)
        if not vals:
            continue
        if direction == "low":
            best_values[key] = min(vals)
            worst_values[key] = max(vals)
        else:
            best_values[key] = max(vals)
            worst_values[key] = min(vals)

    def fmt_change(val, bl):
        if bl == 0:
            return ""
        pct = (val - bl) / bl * 100
        return f" ({'+' if pct > 0 else ''}{pct:.1f}%)"

    def color_cell(val_str, method_name, key):
        if not should_color or key not in best_values:
            return val_str
        val = metric_values[method_name][key]
        if math.isclose(val, best_values[key], rel_tol=1e-9, abs_tol=1e-12):
            return f'<font color="green">**{val_str}**</font>'
        if math.isclose(val, worst_values[key], rel_tol=1e-9, abs_tol=1e-12):
            return f'<font color="red">*{val_str}*</font>'
        return val_str

    for method_name, results in all_results.items():
        comp_ratio = "N/A" if "Baseline" in method_name else method_name.split("_")[-1]

        ppl = results.get("mean_ppl_values", float("nan"))
        ttft = results.get("mean_ttft_values", float("nan")) * 1000
        tpot = results.get("mean_tpot_values", float("nan")) * 1000
        throughput = results.get("mean_throughput_values", float("nan"))
        flops = results.get("mean_flops_values", float("nan")) / 1e9
        comp_len = results.get("mean_compressed_seq_lens", float("nan"))

        is_bl = "Baseline" in method_name

        ppl_s = f"{ppl:.4f}" + (fmt_change(ppl, bl_ppl) if not is_bl else "")
        ttft_s = f"{ttft:.4f}" + (fmt_change(ttft, bl_ttft) if not is_bl else "")
        tpot_s = f"{tpot:.4f}" + (fmt_change(tpot, bl_tpot) if not is_bl else "")
        thr_s = f"{throughput:.4f}" + (fmt_change(throughput, bl_throughput) if not is_bl else "")
        flops_s = f"{flops:.4f}" + (fmt_change(flops, bl_flops) if not is_bl else "")

        ppl_s = color_cell(ppl_s, method_name, "ppl")
        ttft_s = color_cell(ttft_s, method_name, "ttft")
        tpot_s = color_cell(tpot_s, method_name, "tpot")
        thr_s = color_cell(thr_s, method_name, "throughput")
        flops_s = color_cell(flops_s, method_name, "flops")

        lines.append(
            f"| {method_name} | {comp_ratio} | {ppl_s} | {ttft_s} | {tpot_s} | "
            f"{thr_s} | {flops_s} | {comp_len:.0f} |"
        )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="KV Cache 压缩算法评测")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--max-context-length", type=int, default=1024)
    parser.add_argument("--compression-ratios", type=float, nargs="+", default=COMPRESSION_RATIOS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs",
                        help="结果输出目录（默认 outputs/）")
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        choices=["wikitext", "pg19"],
                        help="要评测的数据集（默认两个都评测）。可选: wikitext, pg19")
    parser.add_argument("--wikitext-max-samples", type=int, default=None,
                        help="wikitext 数据集的最大评测样本数（默认不限制，评测全部有效条目）。仅对 wikitext 有效，pg19 固定为 1 条")
    parser.add_argument("--methods", type=str, nargs="+", default=None,
                        choices=["Baseline", "Knorm", "SnapKV", "PyramidKV"],
                        help="要评测的方法（默认全部）。可选: Baseline, Knorm, SnapKV, PyramidKV")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 加载模型
    model_source = args.model_dir
    if not os.path.exists(model_source):
        print(f"\n本地模型目录不存在，从 HuggingFace 加载: {MODEL_ID}")
        model_source = MODEL_ID
    else:
        print(f"\n加载模型: {model_source}")

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    print(f"模型加载完成: {model.config.num_hidden_layers} 层, "
          f"{model.config.num_attention_heads} 头, "
          f"hidden_size={model.config.hidden_size}")

    # 全局 GPU 预热：多次 forward pass 使 GPU 达到稳定频率
    if torch.cuda.is_available():
        print("GPU 预热中...")
        dummy = torch.randint(0, 1000, (1, 256), device=device)
        with torch.no_grad():
            for _ in range(5):
                model(dummy)
            torch.cuda.synchronize()
        clear_gpu()
        print("GPU 预热完成")

    # 加载数据集
    print("\n加载数据集...")
    datasets_config = {}
    selected_datasets = set(args.datasets) if args.datasets else {"wikitext", "pg19"}

    if "wikitext" in selected_datasets:
        wikitext_path = os.path.join(args.data_dir, "wikitext")
        if os.path.exists(wikitext_path):
            wikitext = load_from_disk(wikitext_path)
            wikitext_texts = [t for t in wikitext["test"]["text"] if len(t.strip()) > 50]
            total_valid = len(wikitext_texts)
            if args.wikitext_max_samples and args.wikitext_max_samples < total_valid:
                n = args.wikitext_max_samples
                indices = np.linspace(0, total_valid - 1, n, dtype=int)
                wikitext_texts = [wikitext_texts[i] for i in indices]
                print(f"  wikitext: {n} 个样本（均匀采样自 {total_valid} 条有效条目）")
            else:
                if args.wikitext_max_samples:
                    print(f"  wikitext: 请求 {args.wikitext_max_samples} 条，但仅有 {total_valid} 条有效条目，使用全部")
                print(f"  wikitext: {total_valid} 个样本（全部有效条目）")
            datasets_config["wikitext"] = wikitext_texts
        else:
            print(f"  警告: wikitext 数据集不存在于 {wikitext_path}，跳过")

    if "pg19" in selected_datasets:
        pg19_path = os.path.join(args.data_dir, "pg19")
        if os.path.exists(pg19_path):
            pg19 = load_from_disk(pg19_path)
            # pg19: 取第 1 条书，截断到 max_context_length * 4 字符
            pg19_text = pg19["test"]["text"][0][:args.max_context_length * 4]
            datasets_config["pg19"] = [pg19_text]
            print(f"  pg19: 1 个样本（第 1 条书，截断到 {len(pg19_text)} 字符）")
        else:
            print(f"  警告: pg19 数据集不存在于 {pg19_path}，跳过")

    # 定义方法
    selected = set(args.methods) if args.methods else {"Baseline", "Knorm", "SnapKV", "PyramidKV"}
    methods = {}
    if "Baseline" in selected:
        methods["Baseline"] = None
    press_map = {"Knorm": KnormPress, "SnapKV": SnapKVPress, "PyramidKV": PyramidKVPress}
    for ratio in args.compression_ratios:
        for name, cls in press_map.items():
            if name in selected:
                methods[f"{name}_{ratio}"] = cls(compression_ratio=ratio)

    # 评测
    if not datasets_config:
        print("错误: 没有可用的数据集，请检查 --datasets 参数和数据目录")
        return

    for dataset_name, texts in datasets_config.items():
        print(f"\n{'='*60}")
        print(f"评测数据集: {dataset_name}")
        print(f"{'='*60}")

        dataset_results = {}

        for method_name, press in methods.items():
            print(f"\n--- {method_name} ---")
            set_seed(args.seed)  # 每个方法开始前重置种子

            results = evaluate_method(
                model, tokenizer, texts, method_name, press, device,
                max_new_tokens=args.max_new_tokens,
                max_context_length=args.max_context_length,
            )

            agg = aggregate_results([results])
            dataset_results[method_name] = agg
            clear_gpu()

        table = format_markdown_table(dataset_results, dataset_name)
        # 保存每个数据集的结果到独立子目录
        ds_dir = os.path.join(os.path.dirname(__file__), args.output_dir, dataset_name)
        os.makedirs(ds_dir, exist_ok=True)

        ds_json_path = os.path.join(ds_dir, "results.json")
        with open(ds_json_path, "w", encoding="utf-8") as f:
            json.dump(dataset_results, f, ensure_ascii=False, indent=2)

        ds_md_path = os.path.join(ds_dir, "results.md")
        with open(ds_md_path, "w", encoding="utf-8") as f:
            f.write(f"# KV Cache 压缩算法评测结果 — {dataset_name}\n\n")
            f.write(table + "\n")

        print(f"\n{dataset_name} 结果已保存到: {ds_dir}")
        print(table)

    if torch.cuda.is_available():
        print(f"\n峰值显存使用: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
