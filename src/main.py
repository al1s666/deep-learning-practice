"""主流程：加载数据 -> 建立索引 -> 检索 -> 评测。"""
import argparse
import json
import sys

from src.config import load_config, PROJECT_ROOT
from src.data import load_dataset
from src.metrics import topk_accuracy, mrr, map_score
from src.retrievers import TfidfRetriever, BM25Retriever, SBERTRetriever, HybridRetriever


def build_retrievers(cfg):
    ngram = cfg["model"]["char_ngram"]
    sbert_cfg = cfg.get("sbert", {})
    model_name = sbert_cfg.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2")
    batch_size = sbert_cfg.get("batch_size", 32)

    bm25 = BM25Retriever(ngram=ngram)
    sbert = SBERTRetriever(model_name=model_name, batch_size=batch_size)
    retrievers = [TfidfRetriever(ngram=ngram), bm25, sbert]

    # Hybrid 复用上面已加载的 bm25/sbert，避免重复加载模型；可通过配置关闭
    if cfg["model"].get("use_hybrid", True):
        retrievers.append(HybridRetriever(bm25=bm25, sbert=sbert))
    return retrievers


def run(cfg):
    ds = load_dataset(cfg["dataset"]["name"], split=cfg["dataset"].get("split", "dev"))
    k_list = cfg["eval"]["k_list"]
    top_k = cfg["model"]["top_k"]

    print(f"数据集: {ds.name}")
    print(f"  语料(标准问句): {len(ds.corpus)} 条")
    print(f"  测试(用户问句): {len(ds.queries)} 条")
    print(f"  来源: {ds.source}")
    print(f"  许可: {ds.license}\n")

    results = {
        "dataset": ds.name,
        "split": ds.split,
        "source": ds.source,
        "url": ds.url,
        "license": ds.license,
        "citation": ds.citation,
        "corpus_size": len(ds.corpus),
        "query_size": len(ds.queries),
        "models": [],
    }

    for retriever in build_retrievers(cfg):
        retriever.index(ds.corpus)
        ranked = retriever.search(ds.queries, top_k=top_k)
        row = {
            "name": retriever.name,
            "topk_acc": {k: topk_accuracy(ranked, ds.golden, k) for k in k_list},
            "mrr": mrr(ranked, ds.golden),
            "map": map_score(ranked, ds.golden),
        }
        results["models"].append(row)

        print(f"=== {retriever.name} ===")
        for k in k_list:
            print(f"  Top-{k} 准确率 : {row['topk_acc'][k]:.4f}")
        print(f"  MRR          : {row['mrr']:.4f}")
        print(f"  MAP          : {row['map']:.4f}\n")

    out_dir = PROJECT_ROOT / cfg["output"]["dir"]
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"results_{ds.name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"结果已保存至 {out_path}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="电商FAQ检索式问答")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--dataset", default=None, help="覆盖配置中的数据集: faq/afqmc/lcqmc")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    run(cfg)


if __name__ == "__main__":
    main()
