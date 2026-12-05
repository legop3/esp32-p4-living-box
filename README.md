# Living Box V5

```sh
git pull
.venv/bin/python living.py train && .venv/bin/python living.py play
```

V5 uses a dedicated authored first-person personality corpus, not V3's templates. The box is aware of its fictional circumstances: a screen, two buttons, no eyes or ears. It seeks approval, reflects on its mistakes, and can remain curious or disagree. It is not sentient. A bounded confidence variable persists alongside history and conditions both training and generation. Approval questions use a heuristic to distinguish approval from ordinary yes/no. The original preference learner and rejected-topic cooldown remain. The base model and size are unchanged, and the teacher remains training-only. Prior checkpoints are preserved. No firmware yet. The training and generated dialogue quality have not been verified on hardware.

## Pretrained model comparison (recommended before any more training)

```sh
.venv/bin/python compare.py bench
.venv/bin/python compare.py play --model hlupak13
```

The benchmark runs Hlupak 10M, Hlupak 13M, Tiny-LM-Chat and unmodified TinyStories on the same two feedback sequences, without training. It saves raw generations, visible answers, errors, actual parameter counts and PC throughput to comparison.json. Human judgment is the quality metric; no automatic intelligence score. The flash numbers are raw weight lower bounds, excluding tokenizer, metadata, firmware and runtime RAM. No model is proven P4-compatible yet. Use --model hlupak10, hlupak13, tinychat, stories or pebble. Pebble uses a custom hybrid architecture and requires explicitly opting into remote code after review (--allow-remote-code); it is excluded from the default run. Hlupak reasoning is hidden from display and tools are disabled; no tool execution is implemented. Tiny-LM-Chat is single-turn with a short context; it receives only the last response as context. Play has separate persistent confidence/history/preferences for each model; --reset resets the chosen model's state. --raw shows unfiltered generation. Existing living.py and checkpoints are untouched.

If TokenizersBackend is missing, upgrade the existing environment with `.venv/bin/python -m pip install --upgrade 'transformers>=5.6,<6'` before running compare.py. No CUDA reinstall is needed.

## Custom model (new experiment)

See [CUSTOM.md](CUSTOM.md) for the separate from-scratch training pipeline and instructions. Do not tune until the base language samples are coherent.
