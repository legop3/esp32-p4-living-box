# Custom Living Box model

This is a separate experiment, starting from random weights. No existing checkpoints are modified.

## Setup and train

```sh
bash setup-custom.sh
.venv/bin/python custom.py prepare
.venv/bin/python custom.py pretrain
.venv/bin/python custom.py sample
```

The preparation stage streams the public TinyStories train/validation splits and learns a 2048-token byte-level BPE vocabulary. It stores 20M training tokens by default (40 MB of uint16 data), not the entire dataset. Pretraining defaults to 10,000 batches of 8 sequences of 256 tokens (20.48M token presentations, approximately one pass worth, sampled randomly). This is a first language-learning experiment, not a sufficient training budget for a reliably coherent model. Evaluate the samples first. Increase data and training substantially if needed; do not regenerate the tokenizer/data underneath a checkpoint. For a longer run on the same prepared data:

```sh
.venv/bin/python custom.py pretrain --resume --steps 50000
.venv/bin/python custom.py sample
```

Checkpoints every 500 steps, including optimizer and RNG state. The learning rate schedule is recalculated for the new total step target when resuming. Use --batch 4 if out of memory. CUDA float16 with gradient scaling is used on the RTX 2060. No fixed time estimate; the trainer reports throughput.

## Teach the personality

Only after the base model writes reasonably coherent English:

```sh
.venv/bin/python custom.py tune
.venv/bin/python custom.py play
```

Direct tokens for yes/no/idle/boot and confidence replace long instruction prompts. The current authored personality dataset is still only about 110 examples; this is a baseline. Additional original examples can be added in custom-dialogue.jsonl using the same history/reply/confidence fields as personality.py. Language replay during tuning helps retain grammar. The separate preference learner updates after statement feedback, not ordinary yes/no questions. Confidence is bounded and persistent. No claim of consciousness.

## Hardware target

8 layers, width 384, FFN 1024, 6 attention heads, 2 KV heads, tied 2048-token embedding, rotary position encoding, RMSNorm, SwiGLU, context 512 (training uses 256). Approximately 13 million parameters; actual count printed at startup. Raw INT4 weights roughly 6–7 MiB; metadata, tokenizer and firmware extra. No SD or networking intended. Native exporter, quantized runtime, P4 acceleration and flash-fit tests are not implemented. PC success does not prove device compatibility.

No training has been executed as part of this commit. The project remains experimental.
