"""
下载脚本：下载 pythia-70m 模型和 wikitext、pg-19 数据集到本地目录。
默认使用系统网络直接下载。如果无法访问 HuggingFace，请手动设置代理环境变量后再运行本脚本。
"""

import os
import argparse

MODEL_NAME = "EleutherAI/pythia-70m"
WIKITEXT_DATASET = "wikitext"
PG19_DATASET = "emozilla/pg19-test"

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def download_model(model_dir: str):
    """下载 pythia-70m 模型"""
    print(f"\n{'='*60}")
    print(f"[INFO] 开始下载模型: {MODEL_NAME}")
    print(f"[INFO] 保存目录: {model_dir}")
    print(f"{'='*60}\n")

    os.makedirs(model_dir, exist_ok=True)

    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=MODEL_NAME,
        local_dir=model_dir,
    )
    print(f"\n[OK] 模型下载完成: {model_dir}")


def download_wikitext(data_dir: str):
    """下载 wikitext 数据集"""
    print(f"\n{'='*60}")
    print(f"[INFO] 开始下载数据集: {WIKITEXT_DATASET}")
    print(f"{'='*60}\n")

    wikitext_dir = os.path.join(data_dir, "wikitext")
    os.makedirs(wikitext_dir, exist_ok=True)

    from datasets import load_dataset
    ds = load_dataset(WIKITEXT_DATASET, "wikitext-2-raw-v1")
    ds.save_to_disk(wikitext_dir)
    print(f"\n[OK] wikitext 下载完成: {wikitext_dir}")


def download_pg19(data_dir: str):
    """下载 pg-19 数据集（仅下载 test split 的 1 条样本用于测试）"""
    print(f"\n{'='*60}")
    print(f"[INFO] 开始下载数据集: {PG19_DATASET}")
    print(f"{'='*60}\n")

    pg19_dir = os.path.join(data_dir, "pg19")
    os.makedirs(pg19_dir, exist_ok=True)

    from datasets import load_dataset, DatasetDict
    # split 切片语法，只下载第 1 条，不拉取完整数据集
    ds = load_dataset(PG19_DATASET, split="test[:1]")
    ds_dict = DatasetDict({"test": ds})
    ds_dict.save_to_disk(pg19_dir)
    print(f"\n[OK] pg-19 下载完成（1 条样本）: {pg19_dir}")


def main():
    parser = argparse.ArgumentParser(description="下载模型和数据集")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR, help="模型保存目录")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="数据集保存目录")
    parser.add_argument("--skip-model", action="store_true", help="跳过模型下载")
    parser.add_argument("--skip-wikitext", action="store_true", help="跳过 wikitext 下载")
    parser.add_argument("--skip-pg19", action="store_true", help="跳过 pg-19 下载")
    args = parser.parse_args()

    if not args.skip_model:
        download_model(args.model_dir)

    if not args.skip_wikitext:
        download_wikitext(args.data_dir)

    if not args.skip_pg19:
        download_pg19(args.data_dir)

    print(f"\n{'='*60}")
    print("[OK] 所有下载任务完成!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
