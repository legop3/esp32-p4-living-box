# Living Box V4

Run:
```sh
git pull
.venv/bin/python living.py train
.venv/bin/python living.py play
```

V4 starts from the original TinyStories-8M weights and does not use V3's mechanically expanded corpus. It uses the existing authored examples and 40 handwritten multi-turn conversations. A frozen base teacher supplies a language preservation KL loss on sampled natural-language continuations. This is experimental and does not guarantee improved output. Default training is limited to 120 steps, with validation-based checkpoint selection. V4 has its own checkpoint, conversation and preferences. Older versions are unchanged.

The sampler reduces the weight on model likelihood, avoids recent replies and penalizes rejected topic words. Two negative statement responses trigger a three-turn fresh-context cooldown, without deleting stored history. Positive feedback and negative feedback on statements still update the small persistent preference model; yes/no answers to questions do not. This is heuristic, not semantic understanding or transformer weight updates on the device. No canned runtime replies. The PC prototype is not yet ESP32 firmware.

Run `.venv/bin/python -m unittest test_living` for lightweight tests.
