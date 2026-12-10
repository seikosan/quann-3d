"""hybridgate ortak altyapı: corpus + split + pencereleme + checkpoint yükleme.

Bu modül `training/train_wiki.py`'den VERİ HAZIRLIK fonksiyonlarını birebir
REPLİKE eder (import edilmez — training paketi matplotlib/contextcloud
side-effect'leri taşır; ayrıca train_wiki.py modül düzeyinde sys.path
dokunur). Kaynak satır atıfları her fonksiyonun docstring'indedir.

CPU-ONLY sabiti: DEVICE = "cpu" (MPS'te R10 kuyruğu koşuyor; hiçbir torch
çağrısı mps cihazı talep etmez, torch.mps.* API'leri çağrılmaz).

Split protokolü (AGENTS.md §4.1): seed=42, %80 train / %10 val / %10 test.
"""
from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger("hybridgate")

# Repo kökü: hybridgate/common.py → hybridgate/ → <repo>
REPO: Path = Path(__file__).resolve().parent.parent

# ---- CPU sabiti (MPS'e DOKUNULMAZ — R10 kuyruğu PID korunur) ----
DEVICE: str = "cpu"

# ---- Protokol sabitleri (R10 s42 combined+cap koşusuyla aynı) ----
SPLIT_SEED: int = 42          # training/train_wiki.py:117 (split_corpus seed=42)
SEQ_LEN: int = 10             # run_r10_seeds4344.sh:19 (--seq-len 10)
BATCH_SIZE: int = 64          # run_r10_seeds4344.sh:19 (--batch 64)
MAX_TEXTS: int = 200000       # run_r10_seeds4344.sh:19 (--max-texts 200000)
MIN_TOKENS: int = SEQ_LEN + 1  # ≥11 token filtresi (train_wiki.py:195)
SHUFFLE_SEED: int = 42
# NOT: orijinal step_test değerlendirmesi iter_shuffled_batches içindeki
# GLOBAL random.shuffle kullanır ve --step test koşusunda global random
# durumunun tohumu AYARLANMAZ (train_wiki.py:43-98; set_seeds yalnız
# step_train'de çağrılır, :179). Bu yüzden 84.38 bit-yeniden-üretilemez bir
# sayıdır; hybridgate determinizm için shuffle'ı random.Random(42) ile
# sabitler. Örnek KÜMESİ aynıdır; yalnız sıra/paket sınırları farklıdır
# (README.md "Sapmalar" bölümü).

CORPUS_DEFAULT: Path = REPO / "data" / "turkish_sentences.txt"
CKPT_DIR_DEFAULT: Path = REPO / "checkpoints" / "r10_200k_d64" / "combined_cap_s42"


def load_txt(path: Path, max_lines: Optional[int] = None,
             min_len: int = 20, max_len: int = 300) -> List[str]:
    """Karakter-uzunluk filtresiyle satır oku.

    `training/train_wiki.py:105-114` (load_txt) ile BİREBİR replica:
    strip edilen satır 20-300 karakter arasıysa alınır; max_lines verilirse
    ilk max_lines SATIR taranır (filtre dışındakiler sayılmaz).
    """
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            t = line.strip()
            if min_len <= len(t) <= max_len:
                texts.append(t)
    return texts


def split_corpus(texts: List[str], seed: int = SPLIT_SEED) -> Tuple[List[str], List[str], List[str]]:
    """AGENTS §4.1 %80/%10/%10 bölme — `training/train_wiki.py:117-132` (split_corpus) ile BİREBİR replica.

    İndeks kopyası random.Random(seed) ile karıştırılır, ardından
    int(n*0.8) / int(n*0.1) kesilir. Girdilere göre saf (deterministik);
    test bölümü yalnız değerlendirme içindir.
    """
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    n = len(idx)
    tr, va = int(n * 0.8), int(n * 0.1)
    return (
        [texts[i] for i in idx[:tr]],
        [texts[i] for i in idx[tr:tr + va]],
        [texts[i] for i in idx[tr + va:]],
    )


def build_examples(encoded_rows: Sequence[Sequence[int]],
                   seq_len: int = SEQ_LEN) -> List[Tuple[List[int], int]]:
    """Her cümleden (pencere, hedef) örnekleri türet.

    Filtre + pencereleme `training/train_wiki.py:193-197` (_encode_valid +
    iter_shuffled_batches iç halkası :50-55) ile aynı semantik:
    ≥ max(MIN_TOKENS, seq_len+1) token'lı cümlelerde i ∈ [0, len-seq_len)
    için (tokens[i:i+seq_len], tokens[i+seq_len]). Not: BPETokenizer.encode
    sonuna <eos> ekler (RESEARCH.md "Ölçülmüş Bulgular", commit e429df6) —
    hedef eos olabilir; eğitim/protokol bunu içerir, replika da içerir.
    """
    examples: List[Tuple[List[int], int]] = []
    # Denetim düzeltmesi (KÜÇÜK): MIN_TOKENS sabiti tanımlıydı ama filtre
    # `seq_len + 1`'i inline yazıyordu. Protokol tabanı artık sabitten;
    # seq_len büyütülürse taban seq_len+1'e yükselir (cümle başına en az
    # bir örnek üretilebilsin). Mevcut çağıranlar seq_len=SEQ_LEN geçtiği
    # için filtre değeri değişmez (test_split.py:92 aynı semantiği korur).
    min_tokens = max(MIN_TOKENS, seq_len + 1)
    for tokens in encoded_rows:
        if len(tokens) < min_tokens:
            continue
        for i in range(len(tokens) - seq_len):
            examples.append((tokens[i:i + seq_len], tokens[i + seq_len]))
    return examples


def make_batches(examples: Sequence[Tuple[List[int], int]],
                 batch_size: int = BATCH_SIZE,
                 shuffle_seed: int = SHUFFLE_SEED) -> List[List[Tuple[List[int], int]]]:
    """Deterministik karıştır + paketle (orijinal iter_shuffled_batches sadeleştirması).

    Orijinal (train_wiki.py:43-98) chunk-temelli yaklaşık küresel karıştırma
    kullanır ve eval'de global random durumu tohumsuzdur; burada tek
    random.Random(shuffle_seed) küresel karıştırma yapılır, 64'lük paketler
    üretilir, son artık paket ayrı pakettir (orijinaldeki `pending` davranışı).
    Örnek kümesi birebir aynıdır; sıra yalnız determinizm için sabitlenir.
    """
    order = list(range(len(examples)))
    random.Random(shuffle_seed).shuffle(order)
    shuffled = [examples[i] for i in order]
    batches: List[List[Tuple[List[int], int]]] = [
        shuffled[b:b + batch_size] for b in range(0, len(shuffled), batch_size)
    ]
    return batches


def load_model_and_tokenizer(ckpt_dir: Path, device: str = DEVICE):
    """R10 combined+cap checkpoint'ini CPU'da eval modunda yükle.

    `training/train_wiki.py:462-484` (step_test) model-yükleme yolunun
    replikası: checkpoint "memory_config" taşıyorsa CloudLMWithMemory
    (config + memory_config), yoksa CloudLM kur; model_state + ego_trace
    (payload'da ayrı anahtar, model_memory.py:165-174) geri yükle;
    model.eval() + no_grad çağrısı çağıranda sorumluluk. map_location="cpu".

    Returns:
        (model, tokenizer, ckpt_payload)
    """
    from cloudlm import BPETokenizer, CloudLM
    from cloudlm.model_memory import CloudLMWithMemory, load_ego_trace

    if device != "cpu":
        raise ValueError(f"hybridgate CPU-ONLY: device={device!r} reddedildi")

    ckpt_path = ckpt_dir / "wiki_cloud_best.pt"
    bpe_path = ckpt_dir / "wiki_bpe.json"
    if not ckpt_path.exists() or not bpe_path.exists():
        raise FileNotFoundError(f"checkpoint/BPE bulunamadı: {ckpt_dir}")

    tok = BPETokenizer.load(str(bpe_path))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg: Dict = ckpt["config"]
    if "memory_config" in ckpt:
        model = CloudLMWithMemory(ckpt["vocab_size"], **cfg, **ckpt["memory_config"])
    else:
        model = CloudLM(ckpt["vocab_size"], **cfg)
    model.load_state_dict(ckpt["model_state"])
    if hasattr(model, "memory_bank"):
        load_ego_trace(ckpt, model)
    model.to(device)
    model.eval()
    if ckpt["vocab_size"] != tok.num_tokens:
        raise ValueError(
            f"vocab uyumsuz: ckpt={ckpt['vocab_size']} bpe={tok.num_tokens}")
    return model, tok, ckpt


def eos_id_of(tokenizer) -> int:
    """`training/train_wiki.py:191` ile aynı: token_to_id("<eos>") or 1."""
    return tokenizer._tokenizer.token_to_id("<eos>") or 1


# ---- append-only log yardımcıları (indexscale/common.py:102-113 deseni) ----

def log_line(path: Path, msg: str) -> None:
    """logs/ APPEND-ONLY (AGENTS §3.3): satır sonu ekle; mevcut içeriğe dokunma."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")


def step_header(path: Path, step: int, total: int, msg: str) -> None:
    """Adım başlığı: `=== [YYYY-MM-DD HH:MM] N/M: mesaj ===` (AGENTS §3.4)."""
    stamp = time.strftime("%Y-%m-%d %H:%M")
    log_line(path, f"=== [{stamp}] {step}/{total}: {msg} ===")
