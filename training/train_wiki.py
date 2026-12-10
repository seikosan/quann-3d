"""
Quann-3D — Adım 2+3: Wikipedia Corpus + Büyük Model
=====================================================
- 200K Türkçe cümle (HuggingFace: NumanKaanKaratas/turkish-sentences)
- BPE tokenizer (20K vocab)
- Büyük model: d_model=256, d_cloud=512, 4 katman, 16D bulut

Kullanım:
  python3 train_wiki.py --step all
  python3 train_wiki.py --step tokenizer
  python3 train_wiki.py --step train
  python3 train_wiki.py --step test
"""

import sys
import os

# Repozitör kökü (CWD'den bağımsız)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
import math
import time
import random
import argparse
import numpy as np

# Ortak mimari (tek kaynak): model + tokenizer'lar cloudlm paketinden
sys.path.insert(0, ROOT)
from cloudlm import BPETokenizer, CloudLM, WordToND, CloudEncoderND  # noqa: F401 (re-export)
# R10: CloudLM + MemoryBank/ego-trace birleşimi (aynı paket, yeni modül)
from cloudlm.model_memory import CloudLMWithMemory, load_ego_trace, save_ego_trace
# R10: ego hata sinyali + geçit — saf mekanizma modülünden (dataset'a bağımsız)
from contextcloud.memory_bank import EgoErrorSignal, ego_gate

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXAMPLE_CHUNK_SIZE = 8192


def iter_shuffled_batches(all_tokens, seq_len, batch_size):
    """Yield shuffled batches without materializing every corpus window."""
    chunks = []
    chunk_start = None
    chunk_count = 0
    chunk_remaining = EXAMPLE_CHUNK_SIZE
    for sentence_idx, tokens in enumerate(all_tokens):
        n_examples = max(0, len(tokens) - seq_len)
        local_start = 0
        while local_start < n_examples:
            take = min(chunk_remaining, n_examples - local_start)
            if chunk_count == 0:
                chunk_start = (sentence_idx, local_start)
            chunk_count += take
            local_start += take
            chunk_remaining -= take
            if chunk_remaining == 0:
                chunks.append((*chunk_start, chunk_count))
                chunk_start = None
                chunk_count = 0
                chunk_remaining = EXAMPLE_CHUNK_SIZE

    if chunk_count:
        chunks.append((*chunk_start, chunk_count))

    # Random chunk order plus per-chunk shuffle approximates a global shuffle,
    # while keeping token-window objects bounded by the chunk size.
    random.shuffle(chunks)
    pending = []
    for sentence_idx, local_start, chunk_count in chunks:
        remaining = chunk_count
        examples = []
        while remaining:
            tokens = all_tokens[sentence_idx]
            n_examples = max(0, len(tokens) - seq_len)
            take = min(remaining, n_examples - local_start)
            if take:
                examples.extend(
                    (tokens[i:i+seq_len], tokens[i+seq_len])
                    for i in range(local_start, local_start + take)
                )
                remaining -= take
            sentence_idx += 1
            local_start = 0

        random.shuffle(examples)
        if pending:
            examples = pending + examples

        full_size = len(examples) // batch_size * batch_size
        for b in range(0, full_size, batch_size):
            yield examples[b:b+batch_size]
        pending = examples[full_size:]

    if pending:
        yield pending


# ─────────────────────────────────────────────
# CORPUS
# ─────────────────────────────────────────────

def load_txt(path, max_lines=None, min_len=20, max_len=300):
    texts = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            t = line.strip()
            if min_len <= len(t) <= max_len:
                texts.append(t)
    return texts


def split_corpus(texts: list, seed: int = 42) -> tuple:
    """AGENTS.md §4.1 veri bölümü: %80 train / %10 validation / %10 test.

    İndeks kopyası ``random.Random(seed)`` ile karıştırılır, ardından
    ``int(n*0.8)`` / ``int(n*0.1)`` kesilir. Girdilerine göre saf
    (deterministik) fonksiyondur; test bölümü yalnız ``step_test``'te okunur.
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


# ─────────────────────────────────────────────
# ADIMLAR
# ─────────────────────────────────────────────

def step_tokenizer(args):
    print(f"\n{'='*60}")
    print("  ADIM 2A: BPE TOKENIZER (Wikipedia)")
    print(f"{'='*60}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    texts = load_txt(args.corpus, args.max_texts)
    print(f"  {len(texts)} cümle")
    
    tok = BPETokenizer(vocab_size=args.bpe_vocab)
    tok.train(texts)
    print(f"  Vocab: {tok.num_tokens} token")
    
    # Örnekler
    print("\n  Tokenizasyon:")
    for w in ["bahçede", "güzelleştirmek", "okullarında", "demokrasi"]:
        print(f"    {w:20s} → {tok.sample_tokens(w)}")
    
    tok_path = os.path.join(args.save_dir, "wiki_bpe.json")
    tok.save(tok_path)
    return tok


def set_seeds(seed: int):
    """Reproducible training."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def step_train(args, tok):
    print(f"\n{'='*60}")
    print("  ADIM 2B+3: MODEL EĞİTİM (Wikipedia + Büyük Model)")
    print(f"{'='*60}")
    
    # Set seeds for reproducibility
    set_seeds(args.seed)
    
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    
    texts = load_txt(args.corpus, args.max_texts)
    print(f"  {len(texts)} cümle")

    # FIXED (2026-11-21, C5): AGENTS §4.1 gereği %80/%10/%10 bölünür. Eğitim
    # yalnız train bölümü üzerinde yapılır; validation her epoch best seçiminde
    # kullanılır; test bölümü eğitimde hiç görülmez (yalnız step_test okur).
    train_texts, val_texts, _test_texts = split_corpus(texts, args.seed)
    eos_id = tok._tokenizer.token_to_id("<eos>") or 1

    def _encode_valid(rows):
        encoded = [tok.encode(t) for t in rows]
        return [t for t in encoded if len(t) >= args.seq_len + 1]

    all_tokens = _encode_valid(train_texts)
    val_tokens = _encode_valid(val_texts)
    print(f"  ≥{args.seq_len+1} token: train {len(all_tokens)} | val {len(val_tokens)} "
          f"| test {len(_test_texts)} (bölüm tohumu={args.seed})")
    if all_tokens:
        print(f"  Ort. uzunluk (train): {np.mean([len(t) for t in all_tokens]):.1f}")
    
    if args.cloudlm_memory:
        # R10: CloudLM + MemoryBank (+ isteğe bağlı ego-trace). Bayraklar
        # kapalıyken aşağıdaki else dalı AYNEN eski yol → bit-identical.
        model = CloudLMWithMemory(
            tok.num_tokens,
            d_model=args.d_model,
            d_cloud=args.d_cloud,
            d_cloud_dim=args.d_dim,
            n_layers=args.layers,
            pool=args.pool,
            cloud_attn=args.cloud_attn,
            cloud_attn_heads=args.cloud_attn_heads,
            attn_scale_init=1.0,
            num_memory=args.num_memory,
            ego_enabled=args.ego_trace,
            ego_alpha=args.ego_alpha,
            ego_eta=args.ego_eta,
            ego_p=args.ego_p,
            ego_threshold=args.ego_threshold,
            ego_trace_cap=args.ego_trace_cap,
        )
    else:
        model = CloudLM(
            tok.num_tokens,
            d_model=args.d_model,
            d_cloud=args.d_cloud,
            d_cloud_dim=args.d_dim,
            n_layers=args.layers,
            pool=args.pool,
            cloud_attn=args.cloud_attn,
            cloud_attn_heads=args.cloud_attn_heads,
            attn_scale_init=1.0,
        )
    model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model: {n_params:,} params")
    print(f"  d_model={args.d_model}, d_cloud={args.d_cloud}, D={args.d_dim}, layers={args.layers}")
    print(f"  Vocab={tok.num_tokens} | Device={device} | Epochs={args.epochs}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # R10 EGO: hata sinyali yalnız varyant koşusunda kurulur; baseline'da None
    # → eğitim döngüsü eski yoluyla birebir çalışır (R9 deseni).
    ego_signal = EgoErrorSignal() if args.ego_trace else None

    # Resume: checkpoint epoch'undan devam et, cosine schedule'ı oradan hizala
    start_epoch = 0
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 0)
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        else:
            for _ in range(start_epoch):
                scheduler.step()
        rng_state = ckpt.get("rng_state", {})
        if "python" in rng_state:
            random.setstate(rng_state["python"])
        if "numpy" in rng_state:
            np.random.set_state(rng_state["numpy"])
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and "cuda" in rng_state:
            torch.cuda.set_rng_state_all(rng_state["cuda"])
        if torch.backends.mps.is_available() and "mps" in rng_state:
            torch.mps.set_rng_state(rng_state["mps"])
        # R10: ego açık bir run'dan devam ediyorsa T'yi geri yükle
        # (R9 deseni: payload'da ayrı "ego_trace" anahtarı; yoksa no-op).
        if hasattr(model, "memory_bank") and load_ego_trace(ckpt, model):
            print("  Ego trace checkpoint'ten geri yüklendi (resume)")
        print(f"  Resume: epoch {start_epoch} checkpoint'undan devam ({args.resume})")

    os.makedirs(args.save_dir, exist_ok=True)
    best_ppl = ckpt.get("best_ppl", float('inf')) if ckpt else float('inf')
    if ckpt is not None and "val_ppl" not in ckpt and val_tokens:
        # C5: eski checkpoint'ın best_ppl'i train-PPL ile ölçülmüştü; val-PPL
        # seçimiyle kıyaslanamaz → seçim sıfırdan başlar.
        best_ppl = float('inf')
        print("  Not: eski şema checkpoint — seçim metriği val-PPL, best_ppl sıfırlandı")

    model.train()
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_loss, n_batches = 0, 0
        
        for batch in iter_shuffled_batches(all_tokens, args.seq_len, args.batch):
            if ego_signal is not None:
                # R10: batch başı pending aktivasyon birikimi sıfırlanır
                # (R9 deseni :421-443).
                model.memory_bank.reset_pending_activation()
            inputs = torch.tensor([e[0] for e in batch], device=device)
            targets = torch.tensor([e[1] for e in batch], device=device)
            mask = (inputs != 0) & (inputs != eos_id)
            
            optimizer.zero_grad()
            logits, next_point, _ = model(inputs, mask)
            word_loss = F.cross_entropy(logits, targets)
            
            target_embedding = model.embedding(targets) * math.sqrt(model.embedding.embedding_dim)
            target_points = model.to_nd(model.norm(target_embedding.unsqueeze(1)))[:, 0]
            point_loss = F.mse_loss(next_point, target_points)
            
            # NaN kontrolü - gradient explosion tespiti
            if not torch.isfinite(word_loss) or not torch.isfinite(point_loss):
                print(f"    ⚠️  Warning: non-finite loss (word={word_loss.item():.4f}, point={point_loss.item():.4f}), skipping", flush=True)
                continue
            
            loss = word_loss + args.point_loss_weight * point_loss
            loss.backward()
            # FIXED (denetim O1): clip backward'tan ÖNCE çağrılıyordu → gradlar
            # henüz None/sıfır olduğundan sessiz no-op idi. Sıra artık
            # train_baseline.py:248-250 ile aynı: backward → clip → step.
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            gate_value = 0.0
            if ego_signal is not None:
                # R10 EGO: ε SADECE word-CE bileşeninden hesaplanır.
                # Karar: point-MSE yardımcı geometri kaybıdır; "bir sonraki
                # kelime ne kadar yanlış" sorusunun cevabı word-CE'dir. R9'da
                # ε zaten tek loss (CE) üzerinden tanımlıydı; point-MSE'yi
                # sokmak geçit kalibrasyonunu görevle ilgisiz sürüklerdi.
                epsilon = ego_signal.update(word_loss.item())
                gate_value = ego_gate(epsilon, args.ego_threshold)
            optimizer.step()
            if ego_signal is not None:
                # R10: T güncellemesi optimizer.step() SONRASI (R9 deseni).
                # Pending aktivasyonlar write() içinde detach'lı birikti;
                # apply_trace_update no_grad çalışır → T off-gradient.
                activation = model.memory_bank.take_pending_activation()
                if activation is not None:
                    model.memory_bank.apply_trace_update(activation, gate_value)
                if getattr(args, "ego_debug", False) and (
                    (n_batches + 1) % 25 == 0 or gate_value > 0.0
                ):
                    # Teşhis (R10 kol3 NaN): runaway kanıtı için ε/gate/A/T
                    # ölçekleri adım adım görünür. Bayrak kapalıyken bu blok
                    # hiç çalışmaz → eğitim yolu bit-identical.
                    mb = model.memory_bank
                    print(f"    [ego] step={n_batches + 1} "
                          f"loss={word_loss.item():.4f} eps={epsilon:.4f} "
                          f"gate={gate_value:.0f} "
                          f"|A|max={activation.abs().max().item():.4f} "
                          f"|T|max={mb.ego_trace.abs().max().item():.4f} "
                          f"||T||={mb.ego_trace.norm().item():.4f}", flush=True)
            epoch_loss += word_loss.item()
            n_batches += 1
        
        scheduler.step()  # Step once per epoch (after optimizer.step)
        avg = epoch_loss / max(n_batches, 1)
        ppl = math.exp(min(avg, 20))
        elapsed = time.time() - t0
        # C5: best seçimi val-PPL ile (§4.1); val boşsa (çok küçük corpus)
        # train-loss PPL'e düşülür ve satırda işaretlenir.
        val_ppl = None
        if val_tokens:
            val_ppl = evaluate_model(model, tok, val_texts, val_tokens,
                                     args, device, eos_id, "val")
            model.train()  # evaluate_model eval modunda bırakır
        sel_ppl = val_ppl if val_ppl is not None else ppl
        if val_ppl is not None:
            print(f"  Epoch {epoch+1:3d}/{args.epochs} | loss={avg:.4f} | train_ppl={ppl:.2f} "
                  f"| val_ppl={val_ppl:.2f} | {elapsed:.0f}s", flush=True)
        else:
            print(f"  Epoch {epoch+1:3d}/{args.epochs} | loss={avg:.4f} | ppl={ppl:.2f} "
                  f"| {elapsed:.0f}s", flush=True)
        
        checkpoint = {
            "epoch": epoch + 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                **({"cuda": torch.cuda.get_rng_state_all()} if torch.cuda.is_available() else {}),
                **({"mps": torch.mps.get_rng_state()} if torch.backends.mps.is_available() else {}),
            },
            "vocab_size": tok.num_tokens,
            "config": {"d_model": args.d_model, "d_cloud": args.d_cloud,
                       "d_cloud_dim": args.d_dim, "n_layers": args.layers,
                       "pool": args.pool, "cloud_attn": args.cloud_attn,
                       "cloud_attn_heads": args.cloud_attn_heads,
                       "max_pos_len": model.pos_enc.pe.shape[0],
                       "attn_scale_init": 1.0},
            # C5: "ppl" artık SEÇİM metriğidir (val-PPL; val yoksa train-PPL).
            "ppl": sel_ppl,
            "train_ppl": ppl,
            **({"val_ppl": val_ppl} if val_ppl is not None else {}),
            "best_ppl": best_ppl,
            "seed": args.seed,
            "split_seed": args.seed,
            "point_loss_weight": args.point_loss_weight,
        }
        if args.cloudlm_memory:
            # R10: bellek yapılandırması AYRI üst seviye anahtarda — mevcut
            # "config" sözlüğü CloudLM taban sınıfının imzasına birebir
            # kalır (§3.1: yalnız yeni anahtar eklenir). step_test bu anahtarı
            # görürse CloudLMWithMemory olarak yeniden kurar.
            checkpoint["memory_config"] = {
                "num_memory": args.num_memory,
                "ego_enabled": args.ego_trace,
                "ego_alpha": args.ego_alpha,
                "ego_eta": args.ego_eta,
                "ego_p": args.ego_p,
                "ego_threshold": args.ego_threshold,
                "ego_trace_cap": args.ego_trace_cap,
            }
            # ego açıkken T'yi payload'a ayrı anahtar olarak yaz (R9 deseni;
            # T persistent=False → state_dict dışında kalmaz, kaybolmaz).
            checkpoint = save_ego_trace(checkpoint, model)
        if (epoch + 1) % 5 == 0:
            torch.save(checkpoint, os.path.join(args.save_dir, f"wiki_cloud_epoch{epoch+1}.pt"))
        
        if sel_ppl < best_ppl:
            best_ppl = sel_ppl
            checkpoint["best_ppl"] = best_ppl
            torch.save(checkpoint, os.path.join(args.save_dir, "wiki_cloud_best.pt"))
    
    total = time.time() - t0
    metric = "val" if val_tokens else "train"
    print(f"\n  ✅ {total:.0f}s ({total/60:.1f}dk) | Best PPL ({metric}): {best_ppl:.2f}")
    tok.save(os.path.join(args.save_dir, "wiki_bpe.json"))
    return model, tok


def evaluate_model(model, tok, texts, all_tokens, args, device, eos_id, split_name="val"):
    """Evaluate model on a dataset, return PPL."""
    model.eval()
    total_loss = 0.0
    n_tokens = 0

    with torch.no_grad():
        for batch in iter_shuffled_batches(all_tokens, args.seq_len, args.batch):
            inputs = torch.tensor([e[0] for e in batch], device=device)
            targets = torch.tensor([e[1] for e in batch], device=device)
            mask = (inputs != 0) & (inputs != eos_id)

            logits, _, _ = model(inputs, mask)
            # O14: token-ağırlıklı ortalama — eskiden batch-başına "mean" loss
            # ağırlıksız toplanıyordu (son eksik batch tam batch ile eşit
            # sayılıyordu). Şimdi Σ loss_sum / Σ hedef token; her örnek 1
            # hedef token. Bu ortalama best seçimini sürükleyen val-PPL'i de
            # içerir.
            loss = F.cross_entropy(logits, targets, reduction="sum")
            total_loss += loss.item()
            n_tokens += len(batch)

    avg_loss = total_loss / max(n_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))
    # FIXED: Keep model in eval mode (don't call model.train() here)
    return ppl


def step_test(args, model=None, tok=None):
    print(f"\n{'='*60}")
    print("  ADIM 4: TEST")
    print(f"{'='*60}")
    
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    
    if model is None:
        ckpt = torch.load(os.path.join(args.save_dir, "wiki_cloud_best.pt"),
                          map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        if "memory_config" in ckpt:
            # R10: ckpt CloudLMWithMemory run'ı → bellek yapılandırmasıyla
            # yeniden kur (memory_config yeni üst-seviye anahtar; "config"
            # taban CloudLM imzasına birebir geçilir).
            model = CloudLMWithMemory(ckpt["vocab_size"], **cfg, **ckpt["memory_config"])
        else:
            model = CloudLM(ckpt["vocab_size"], **cfg)
        model.load_state_dict(ckpt["model_state"])
        if hasattr(model, "memory_bank") and load_ego_trace(ckpt, model):
            # R10/R9 deseni: final test ÖNCESİ ego_trace geri yüklenir
            # (T persistent=False → state_dict'te değil, ayrı payload anahtarı).
            print("  Ego trace checkpoint'ten geri yüklendi (final test için)")
        print(f"  Loaded: epoch {ckpt['epoch']}, PPL {ckpt['ppl']:.2f}")
    
    if tok is None:
        tok = BPETokenizer.load(os.path.join(args.save_dir, "wiki_bpe.json"))
    
    model.to(device)
    eos_id = tok._tokenizer.token_to_id("<eos>") or 1
    
    # Evaluation on held-out set
    if args.eval_split > 0:
        print("\n  📊 EVALUATION (AGENTS §4.1 — %10 test bölümü, held-out):")
        # FIXED (2026-11-21, C5): step_train artık §4.1 uyarınca %80 train /
        # %10 val / %10 test kullanıyor. Burada AYNI tohumla aynı bölünme
        # türetilir; test bölümü eğitimde hiç görülmemiştir. (Eski head-holdout
        # kesim eğitim verisiyle çakışıyordu — REFACTOR_PLAN C5.)
        texts = load_txt(args.corpus, args.max_texts)
        train_texts, _val_texts, test_texts = split_corpus(texts, args.seed)
        test_tokens = [tok.encode(t) for t in test_texts if len(t) >= args.seq_len + 1]
        test_ppl = evaluate_model(model, tok, test_texts, test_tokens, args, device, eos_id, "test")
        print(f"    Test PPL (held-out): {test_ppl:.2f}")

        # Train bölümü — referans kıyas (overfit gap)
        train_tokens = [tok.encode(t) for t in train_texts if len(t) >= args.seq_len + 1]
        train_ppl = evaluate_model(model, tok, train_texts, train_tokens, args, device, eos_id, "train")
        print(f"    Train PPL: {train_ppl:.2f}")
        print(f"    Gap (test − train): {test_ppl - train_ppl:.2f}")
    
    # Üretim
    print("\n  🧪 ÜRETİM:")
    prompts = [
        "Türkiye'nin başkenti",
        "bilgisayar bilimlerinde",
        "sanat tarihi açısından",
        "ekonomik büyüme",
        "demokrasi ve insan",
    ]
    for p in prompts:
        tokens = torch.tensor([tok.encode(p)], device=device)
        result = model.generate(tokens, max_new=12, temperature=0.7, eos_id=eos_id)
        out = tok.decode(result[0].tolist())
        print(f"    {p:30s} → {out[:70]}")
    
    # Geometri
    print("\n  🔬 GEOMETRİ:")
    sents = [
        "Türkiye Avrupa ile Asya arasında bir köprüdür",
        "bilim teknolojide önemli rol oynar",
        "sanat toplumun aynası gibidir",
    ]
    for sent in sents:
        tokens = torch.tensor([tok.encode(sent)], device=device)
        mask = (tokens != 0) & (tokens != eos_id)
        pts = model.get_cloud(tokens, mask)
        enc = tok._tokenizer.encode(sent)
        print(f"\n    \"{sent[:50]}\"")
        print(f"    {len(enc.tokens)} token | {pts.shape[1]}D bulut")
        n = len(enc.tokens)
        if n > 1:
            all_d = [float(np.linalg.norm(pts[i]-pts[j])) for i in range(n) for j in range(n) if i!=j]
            print(f"    Min/Max dist: {min(all_d):.3f}/{max(all_d):.3f}")
    
    # Görsel
    sent = "Türkiye Avrupa ile Asya arasında bir köprüdür"
    tokens = torch.tensor([tok.encode(sent)], device=device)
    mask = (tokens != 0) & (tokens != eos_id)
    pts = model.get_cloud(tokens, mask)[:, :3]
    enc = tok._tokenizer.encode(sent)
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(enc.tokens), 2)))
    for i, (t, p) in enumerate(zip(enc.tokens, pts)):
        ax.scatter(*p, s=150, color=colors[i%10], edgecolors='black', linewidth=0.5)
        ax.text(p[0], p[1], p[2], f" {t[:8]}", fontsize=8, color=colors[i%10])
    ax.set_title(f"Wikipedia Bulut: {sent[:50]!r}")
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    plt.tight_layout()
    path = os.path.join(args.save_dir, "wiki_cloud_test.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  📸 {path}")
    print("\n  ✅ TEST TAMAM")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=str, default="all",
                       choices=["tokenizer", "train", "test", "all"])
    parser.add_argument("--corpus", type=str,
                        default=os.path.join(ROOT, "data", "turkish_sentences.txt"))
    parser.add_argument("--max-texts", type=int, default=100000)
    parser.add_argument("--bpe-vocab", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--d-cloud", type=int, default=512)
    parser.add_argument("--d-dim", type=int, default=32,
                        help="Bulut nokta boyutu D (varsayılan: 32, varyantlar: 64/128)")
    parser.add_argument("--layers", type=int, default=8,
                        help="Transformer katman sayısı (varsayılan: 8, önceki: 4)")
    parser.add_argument("--pool", type=str, default="max", choices=["max", "attn"])
    parser.add_argument("--cloud-attn", action="store_true",
                        help="Enable R2 cloud self-attention (pooling öncesi nokta-üstü attention)")
    parser.add_argument("--cloud-attn-heads", type=int, default=8,
                        help="Cloud self-attention head sayısı (varsayılan: 8, önceki: 4)")
    parser.add_argument("--save-dir", type=str,
                        default=os.path.join(ROOT, "checkpoints", "wiki_checkpoints"))
    parser.add_argument("--resume", type=str, default=None,
                        help="Devam edilecek checkpoint yolu (örn. wiki_checkpoints_wiki1500k/wiki_cloud_best.pt)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (varsayılan: 42)")
    parser.add_argument("--point-loss-weight", type=float, default=0.1,
                        help="Point loss weight in total loss (varsayılan: 0.1)")
    parser.add_argument("--grad-clip", type=float, default=0.5,
                        help="Gradient clipping norm (varsayılan: 0.5)")
    parser.add_argument("--eval-split", type=float, default=5.0,
                        help="0 = test/rapor adımını kapat (C5 sonrası oran sabit: "
                             "§4.1 %%80/%%10/%%10; varsayılan: 5.0 = açık)")
    # --- R10: CloudLM + MemoryBank + ego-trace (tümü varsayılan KAPALI/nötr) ---
    parser.add_argument("--cloudlm-memory", action="store_true",
                        help="CloudLMWithMemory kur: word/point head öncesi "
                             "MemoryBank okuma enjeksiyonu (zero-init mem_inject "
                             "→ init anında baseline bit-identical)")
    parser.add_argument("--ego-trace", action="store_true",
                        help="EGO off-gradient iz belleği (R9): --cloudlm-memory "
                             "gerektirir; ε yalnız word-CE'den, T güncellemesi "
                             "optimizer.step() sonrası no_grad içinde")
    parser.add_argument("--num-memory", type=int, default=32,
                        help="Bellek slotu sayısı (varsayılan: 32, R9 sabiti)")
    parser.add_argument("--ego-alpha", type=float, default=1.0,
                        help="EGO enjeksiyon katsayısı alpha (M_eff = M + alpha*T)")
    parser.add_argument("--ego-eta", type=float, default=0.05,
                        help="EGO güncelleme adım büyüklüğü eta")
    parser.add_argument("--ego-p", type=float, default=2.0,
                        help="EGO aktivasyon üssü p (|A|^p; patent aralığı 1.5 < p <= 3.0)")
    parser.add_argument("--ego-threshold", type=float, default=0.5,
                        help="EGO hata geçidi eşiği: yalnız ε > eşik iken geçit açılır")
    parser.add_argument("--ego-trace-cap", type=float, default=None,
                        help="R10 teşhis düzeltmesi: T büyüklüğü sınırı ρ "
                             "(güncelleme sonrası ‖T‖ > ρ·‖M‖ ise T yeniden "
                             "ölçeklenir). None = sınır yok (R9 davranışı). "
                             "Sınırsız birikim 200K/50ep'de forward "
                             "overflow → NaN yapıyordu "
                             "(logs/run_r10_combined_s42.log:33843).")
    parser.add_argument("--ego-debug", action="store_true",
                        help="Ego teşhis logu (R10 kol3 NaN teşhisi): her 25 "
                             "adımda + geçit 0→1 açılışında loss/ε/gate/|A|/|T| "
                             "satırı basılır. Davranışı DEĞİŞTİRMEZ; bayrak "
                             "kapalıyken eğitim yolu bit-identical.")
    args = parser.parse_args()
    if args.ego_trace and not args.cloudlm_memory:
        parser.error("--ego-trace yalnız --cloudlm-memory ile kullanılabilir "
                     "(ego iz belleği CloudLMWithMemory'nin MemoryBank'indedir)")

    print("=" * 60)
    print("  QUANN-3D — WIKIPEDIA + BÜYÜK MODEL")
    print("=" * 60)

    tok = None
    model = None

    # R10 BPE kararı: tokenizers BpeTrainer'RNG YOKTUR → aynı corpus + aynı
    # satır sırasıyla eğitim deterministiktir (merge sırası tek geçişlidir).
    # Ancak varyant kolları farklı --save-dir kullanır ve o dizinde
    # wiki_bpe.json bulunmaz. §4.2 deseni (run_rev1_20k.sh): kol1 BPE'yı
    # üretir, kol2/3 kopyalar (cp checkpoints/.../wiki_bpe.json <kol>/).
    # Bu paylaşım garantili olduğundan --bpe-load EKLENMEDİ: ikinci bir
    # yükleme yolu yalnızca "hangi BPE?" belirsizliği (iki doğruluk kaynağı)
    # yaratırdı. Determinizm + cp paylaşımı yeterli.
    if args.step in ("tokenizer", "all"):
        if args.resume:
            # resume: mevcut BPE'yi aynen kullan (yeniden tokenize ETME)
            tok = BPETokenizer.load(os.path.join(args.save_dir, "wiki_bpe.json"))
            print(f"  Resume: mevcut BPE yüklendi ({os.path.join(args.save_dir, 'wiki_bpe.json')})")
        else:
            tok = step_tokenizer(args)
    
    if args.step in ("train", "all"):
        if tok is None:
            tok = BPETokenizer.load(os.path.join(args.save_dir, "wiki_bpe.json"))
        model, tok = step_train(args, tok)
    
    if args.step in ("test", "all"):
        step_test(args, model, tok)


if __name__ == "__main__":
    main()
