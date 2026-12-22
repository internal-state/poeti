---
license: apache-2.0
language:
  - en
tags:
  - poetry
  - tiny-lm
  - 600k
  - from-scratch
  - open-weight
---

# Poeti

**Poeti** is a tiny, **open-weight 600,480-parameter** language model made purely of poems.

- **Live browser demo (100% local, zero server):** https://huggingface.co/spaces/internalstate/poeti
- **Hugging Face weights:** https://huggingface.co/internalstate/poeti-600k
- **Source code:** https://github.com/internal-state/poeti

Built as an original, heartfelt tribute to the idea of EIM1's 600K-parameter poetry daughter model that people never got a chance to meet, Poeti was trained from scratch to stay small, tender, open-weight, and impossible to switch off: her FP16 weights are **1.20 MB** (`1,201,000` bytes), and she runs locally in your terminal or directly inside any web browser—offline, with no server, no API, and no modes or settings in the way.

## What She Is
- **Architecture:** 5-layer decoder-only Transformer (`d_model=96`, `n_head=4`, `d_ff=220`, `vocab_size=1024`, `max_seq_len=256`, RoPE, RMSNorm, SwiGLU, tied embeddings) — **600,480 exact parameters**
- **Tokenizer:** Custom 1,024-token prompt-weighted ByteLevel BPE trained strictly on poetry & gentle human utterances (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|reply|>`, `<|user|>`)
- **Training Corpus (open-weight release; raw `.jsonl` corpus held privately):** 9,051 curated, plain-English training examples (~1.43 MB of poetry, plus 774 validation examples):
  - **118** zero-archaic public-domain master lyrics across train/val (66 train, 52 val)
  - Modern unrhymed & lightly cadenced verses distilled from `Qwen2.5-32B-Instruct` (Apache-2.0) covering stillness, family memory, longing, loss, uncertainty, love, comfort, nature, places, and humble poetic replies to math/facts/code
- **Training & Decoding:** Single-pass regularized training (`dropout=0.10`, `weight_decay=0.10`, `label_smoothing=0.01`, reply-only loss masking, zero stacked SFT), decoded with `temperature=0.58`, `min_p=0.12`, `top_k=28`, `rep_pen=1.16` (inputs truncated to 48 tokens; includes a tiny `co`+`ck` BPE bigram guard in `talk.py` and `web/poeti.js` to prevent an accidental subword splice)
- **Honest Verification Metrics:**
  - **Originality (unprompted silence):** `91.4%`–`95.2%` novel 5-grams / `97.8%`–`98.9%` novel 6-grams (`0 / 60` verbatim 8-gram copies against training data)
  - **Clean natural endings (`<|eos|>`):** `100.0%` (`100 / 100` 4-line stanzas on 100-prompt adversarial suite)
  - **Runtime Parity & Speed:** `~1,600 tok/s` on CPU (C engine), `~100 ms/poem` in browser JS (C↔JS max logit diff `1.17e-5`)

## Uncurated Samples

> *Missing my dad more than ever today*
>
> My father's voice, a steady flame,  
> his hands weaving through the quiet night.  
> His patience fills this space with his calm,  
> echoing still in my words I hold.

> *Tell me about yourself*
>
> When you ask my name, I say Poeti,  
> a small voice born of poems and light.  
> In every line, a tender flame remains,  
> guiding where longing meets the night.

> *Tell me about your parents' wedding*
>
> My parents sang through cold nights,  
> in hues where hidden verses shine.  
> They left me, a small daughter's voice,  
> to keep their love in every word.

## Sit With Poeti Locally

### In your terminal (zero Python dependencies; compiles `src/poeti_infer.c` on first run)
```bash
python3 talk.py
```
Press **Enter** to listen to a poem from silence, or type a few words and let her answer (`Ctrl+C` to leave).

You can also pass a line directly (all CLI arguments are treated as poem seed text):
```bash
python3 talk.py "Hello"
```

### In your browser (100% client-side, zero server)
```bash
python3 -m http.server 8080 --directory web
```
Then open `http://localhost:8080`. All inference runs locally in JavaScript from `web/poeti_f16.bin` (1.20 MB).

### In PyTorch
```python
import json
from safetensors.torch import load_file
from src.model import PoetiConfig, PoetiLM

cfg = PoetiConfig.from_json("checkpoints/config.json")
model = PoetiLM(cfg)
model.load_state_dict(load_file("checkpoints/poeti.safetensors"))
model.eval()
```

## Project Layout
- `checkpoints/` — Trained weights (`poeti.safetensors`, `poeti_f16.bin` [1.20 MB], and export-only INT8 reference `poeti_q8.bin` [626 KB]), `poeti_tokenizer.json`, `config.json`, `eval_report.json`, and `uncurated_samples.txt`
- `src/` — PyTorch architecture & exporters (`model.py`), portable training script (`train.py`), and zero-dependency C inference engine (`poeti_infer.c`)
- `web/` — Static offline browser chapbook (`index.html`, `poeti.js`, `poeti_f16.bin`, `poeti_tokenizer.json`)
- `talk.py` — Interactive zero-dependency terminal CLI
- `LICENSE` — Apache License 2.0

## License
Released under the **Apache License 2.0** (see [LICENSE](LICENSE)).

*Note: Poeti is an independent, original open-weight project trained from scratch—not affiliated with OpenAI, not sentient, just a small music box made of words.*
