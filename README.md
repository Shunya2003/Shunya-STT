# ShunyaSTT v1

After making [ShunyaVoice](https://github.com/Shunya2003/Shunya-audio) (a small TTS from scratch), I wanted to see if I could build the other half too — a tiny, fast speech-to-text model for **English, Hindi, and Marathi** that runs offline on a normal laptop CPU.

So I trained one completely from scratch on free Kaggle GPUs. No pretrained weights, no teacher model, no GPU needed to run it.

The whole thing — speech recognition, language detection, a small bigram language model, and punctuation/capitalization — fits in **24 MB** and runs at **67–167× real-time** on a MacBook Air CPU.

It isn't trying to beat Whisper-large. It only saw ~250 hours of speech, so English still makes spelling mistakes and fast noisy Marathi can be rough. I'm sharing it openly as v1 to learn and improve it in v2.

— Shunya Studio

Weights: [Hugging Face](https://huggingface.co/ShUnYA200/ShunyaSTT-v1) · Try it free: [Open in Colab](https://colab.research.google.com/github/Shunya2003/Shunya-STT/blob/main/demo_colab.ipynb)

## Quick start

```bash
git clone https://github.com/Shunya2003/Shunya-STT.git
cd Shunya-STT
pip install -r requirements.txt
python3 shunya_stt.py your_audio.wav
```

The ONNX weights (~24 MB total) download automatically from Hugging Face the first time you run it.

Options:
- `--lang auto` (default — detects English, Hindi, or Marathi automatically), or force `en`, `hi`, `mr`
- `--fast` skips beam search for ~150× real-time greedy decoding
- `--no-punct` outputs raw lowercase text

From Python:

```python
from shunya_stt import ShunyaSTT

stt = ShunyaSTT()
out = stt.transcribe_file("hello.wav")
print(out["lang"], out["text"])
```

## Honest numbers

Measured on 600 held-out validation clips (200 per language) on a MacBook Air CPU with the INT8 ONNX model:

| Language | Validation set | Greedy CTC | With Bigram LM |
| :--- | :--- | :--- | :--- |
| English | LibriSpeech `dev-clean` | 19.00% WER · 8.17% CER | **15.71% WER · 6.99% CER** |
| Hindi | AI4Bharat `Rasa` | 24.40% WER · 8.47% CER | **19.51% WER · 7.12% CER** |
| Marathi | AI4Bharat `IndicVoices` (spontaneous) | 44.25% WER · 19.48% CER | **40.10% WER · 18.25% CER** |

- **Speed (MacBook Air CPU):** `67.6× real-time` full 4-model pipeline (`86–167× real-time` in `--fast` greedy mode).
- **Language ID (`ShunyaLID`):** `97.97%` validation accuracy across EN / HI / MR.
- **Punctuation (`ShunyaPunct`):** `97.97%` token accuracy.

## What's inside (24.1 MB total)

| Part | File | Size | What it does |
| :--- | :--- | ---: | :--- |
| **ShunyaSTT v1** | `shunya_stt_v1_int8.onnx` | 18.4 MB | 14.1M U-Net Conformer (`4× → 8× → 4×`) with weight-tied Self-Conditioned CTC |
| **ShunyaPunct v1** | `shunya_punct_v1_int8.onnx` | 3.0 MB | 2.7M 4-layer Transformer that restores `. , ? ! ।` and capitalization |
| **Bigram LM** | `shunya_bigram_lm.json.gz` | 2.0 MB | Compact EN / HI / MR word & bigram scorer for beam search |
| **ShunyaLID v1** | `shunya_lid_v1_int8.onnx` | 0.7 MB | 567K Conv1d + attentive pooling language detector |
| **Tokenizer** | `tokenizer.model` | 36 KB | 2,048-token joint Latin + Devanagari SentencePiece BPE |

## What it's still bad at

- **English spelling on rare words:** It only saw ~120 hours of English (`LibriSpeech`), so Whisper-tiny (~7.5% WER) is still more accurate on English.
- **Noisy, fast street Marathi:** Clean Marathi comes out very close to exact, but fast conversational recordings with background chatter still trip it up.
- **Heavy background noise:** It wasn't trained on noisy street audio yet (adding clean non-speech noise augmentation is next for v2).

## Trained on

All open datasets, zero forced aligners, zero non-commercial tools:
- **English:** [LibriSpeech](https://www.openslr.org/12/) (`train-clean-100` + `train-clean-360`, CC BY 4.0)
- **Hindi & Marathi:** [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (CC BY 4.0), [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) (CC BY 4.0), and [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) (CC0 / CC BY 4.0)
- **Punctuation text:** [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (EN, HI, MR)

Thank you to AI4Bharat, OpenSLR, and everyone who recorded and shared these openly.

## What's next

- More training hours (full LibriSpeech 960h + more IndicVoices) + clean non-speech noise for v2
- Live browser mic demo via `onnxruntime-web`
- Connecting ShunyaSTT + ShunyaVoice for an offline EN / HI / MR speech-to-speech assistant

## License

Apache 2.0 — code and weights.
