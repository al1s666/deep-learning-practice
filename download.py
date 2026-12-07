"""下载 AFQMC / LCQMC 原始数据到 data/raw/。

- AFQMC: Google Storage（CLUE 官方发布 zip，含 train/dev/test.json）
- LCQMC: 百度 BOS（PaddleNLP 镜像，含 train/dev/test.tsv + License.pdf / User_Agreement.pdf）

用法:
    python download.py            # 下载全部
    python download.py afqmc      # 仅 afqmc
    python download.py lcqmc      # 仅 lcqmc
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"

SOURCES = {
    "afqmc": {
        "url": "https://storage.googleapis.com/cluebenchmark/tasks/afqmc_public.zip",
        "dest": "afqmc",
        "strip_prefix": "",
    },
    "lcqmc": {
        "url": "https://bj.bcebos.com/paddlenlp/datasets/lcqmc.zip",
        "dest": "lcqmc",
        "strip_prefix": "lcqmc/",
    },
}

_opener = urllib.request.build_opener()
_opener.addheaders = [("User-Agent", "Mozilla/5.0")]


def _download(url, dest_path):
    print(f"  下载: {url}")
    with _opener.open(url, timeout=120) as resp, open(dest_path, "wb") as f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    print(f"  已保存: {dest_path} ({dest_path.stat().st_size} bytes)")


def _extract(zip_path, out_dir, strip_prefix):
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            if m.startswith("__MACOSX") or m.endswith("/"):
                continue
            rel = m[len(strip_prefix):] if strip_prefix and m.startswith(strip_prefix) else m
            if not rel or rel.startswith("/") or ".." in rel:
                continue
            dest = out_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(dest, "wb") as dst:
                dst.write(src.read())


def download(name):
    info = SOURCES[name]
    out_dir = RAW / info["dest"]
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "source.zip"

    if zip_path.exists():
        print(f"[{name}] 已存在 {zip_path}，跳过下载（如需重下请删除该文件）")
    else:
        _download(info["url"], zip_path)

    _extract(zip_path, out_dir, info["strip_prefix"])
    print(f"[{name}] 解压完成，文件：")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"    {p.relative_to(RAW)}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    names = sys.argv[1:] or ["all"]
    if "all" in names:
        names = list(SOURCES)
    for n in names:
        if n not in SOURCES:
            print(f"未知数据集: {n}，可选 {list(SOURCES)}")
            continue
        download(n)
    print("\n数据来源（用于文档标注出处）：")
    for n in SOURCES:
        print(f"  {n}: {SOURCES[n]['url']}")
