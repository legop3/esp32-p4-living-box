# Living Box V5

```sh
git pull
.venv/bin/python living.py train && .venv/bin/python living.py play
```

V5 uses a dedicated authored first-person personality corpus, not V3's templates. The box is aware of its fictional circumstances: a screen, two buttons, no eyes or ears. It seeks approval, reflects on its mistakes, and can remain curious or disagree. It is not sentient. A bounded confidence variable persists alongside history and conditions both training and generation. Approval questions use a heuristic to distinguish approval from ordinary yes/no. The original preference learner and rejected-topic cooldown remain. The base model and size are unchanged, and the teacher remains training-only. Prior checkpoints are preserved. No firmware yet. The training and generated dialogue quality have not been verified on hardware.
