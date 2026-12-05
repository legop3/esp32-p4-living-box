# ESP32-P4 Living Box

A strange little offline language-model creature with two buttons. Positive means yes or approval; negative means no or disagreement. It can also disagree and think independently. No canned runtime dialogue.

## Run

```sh
bash setup.sh
.venv/bin/python living.py train
.venv/bin/python living.py play
```

V2 starts from pretrained TinyStories-15M, saves the best validation checkpoint to checkpoint-v2, and uses a separate state-v2.json so old repetitive conversations do not contaminate it. Do not resume V1. Training defaults to 125 steps with early stopping. Use --base roneneldan/TinyStories-8M on train if desired; play loads the saved checkpoint. Play accepts +, -, Enter (idle), q; --temperature adjusts sampling. Feedback is logged, not used for live weight updates. The synthetic dataset is still small and held-out loss is only a rough indicator of generalization. No hardware export or firmware yet.
