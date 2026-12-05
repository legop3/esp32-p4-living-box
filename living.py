import argparse
import json
import random
import re
import math
from feedback import Preferences
from corpus import build_corpus
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoint-v3"
BASE = "roneneldan/TinyStories-8M"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONTEXT = 384

def prompt(history):
    return "A little box thinks and talks. Positive means yes or approval. Negative means no or disagreement. Idle means no answer.\n" + "\n".join(history[-16:]) + "\nBox:"

def load(source):
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(source).to(DEVICE)
    return tok, model

def batch(rows, tok):
    pairs = []
    for row in rows:
        r = tok.encode(" " + row["reply"], add_special_tokens=False)[:CONTEXT-2] + [tok.eos_token_id]
        p = tok.encode(prompt(row["history"]), add_special_tokens=False)[-(CONTEXT-len(r)):]
        pairs.append((p+r, [-100]*len(p)+r))
    width = max(len(i) for i,l in pairs)
    ids, labels, masks = [], [], []
    for i,l in pairs:
        n = width-len(i)
        ids.append(i+[tok.pad_token_id]*n)
        labels.append(l+[-100]*n)
        masks.append([1]*len(i)+[0]*n)
    return {k:torch.tensor(v,device=DEVICE) for k,v in zip(("input_ids","labels","attention_mask"),(ids,labels,masks))}

def train(args):
    random.seed(17)
    torch.manual_seed(17)
    tok,model = load(str(CKPT) if args.resume else args.base)
    print("Device:", DEVICE, "parameters:",sum(p.numel() for p in model.parameters()),flush=True)
    rows = [json.loads(s) for s in (ROOT/"examples.jsonl").read_text().splitlines() if s.strip()]
    extra, heldout = build_corpus()
    random.shuffle(rows)
    val = rows[:12] + heldout
    rows = rows[12:] + extra
    print(f"Training examples: {len(rows)}, validation: {len(val)}", flush=True)
    best = float("inf")
    stale = 0
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr)
    model.train()
    for step in range(1,args.steps+1):
        opt.zero_grad(set_to_none=True)
        loss = model(**batch(random.choices(rows,k=args.batch),tok)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if step==1 or step%25==0 or step==args.steps:
            model.eval()
            with torch.no_grad():
                v = sum(model(**batch(val[i:i+8],tok)).loss.item()*len(val[i:i+8]) for i in range(0,len(val),8))/len(val)
            model.train()
            print(f"{step}/{args.steps} train={loss.item():.3f} validation={v:.3f}",flush=True)
            if v < best:
                best, stale = v, 0
                model.save_pretrained(CKPT)
                tok.save_pretrained(CKPT)
            else:
                stale += 1
                if stale >= 3:
                    print("Validation stopped improving; keeping best checkpoint.")
                    break

@torch.inference_mode()
def generate(tok,model,history,temperature=0.72,preferences=None):
    ids = tok.encode(prompt(history),add_special_tokens=False,return_tensors="pt").to(DEVICE)[:,-(CONTEXT-64):]
    recent = {x[5:].strip().casefold() for x in history if x.startswith("Box: ")}
    candidates = []
    for _ in range(6):
        out = model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=64,min_new_tokens=4,do_sample=True,temperature=temperature,top_p=0.90,top_k=40,repetition_penalty=1.10,no_repeat_ngram_size=3,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        reply = tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
        reply = re.split(r"\n|Box:|Input:",reply)[0].strip()
        if reply and reply.casefold() not in recent:
            candidates.append(reply)

    if not candidates:
        return ""
    # Rank sampled thoughts using model likelihood and learned feedback.
    def score(reply):
        r = tok.encode(" "+reply,add_special_tokens=False,return_tensors="pt").to(DEVICE)
        full = torch.cat((ids,r),dim=1)
        labels = full.clone()
        labels[:,:ids.shape[1]] = -100
        quality = -model(full,labels=labels).loss.item()
        novelty = -max((len(set(reply.lower().split()) & set(x.lower().split())) / max(1,len(set(reply.lower().split()) | set(x.lower().split()))) for x in recent),default=0)
        return quality + 0.5*novelty + (preferences.score(reply) if preferences else 0)
    return max(candidates,key=score)

def play(args):
    if not (CKPT / "config.json").exists():
        raise SystemExit("No trained V3 checkpoint. Run living.py train first.")
    tok,model=load(str(CKPT))
    model.eval()
    path=ROOT/"state-v3.json"
    preferences=Preferences(ROOT/"preferences-v3.json")
    history=json.loads(path.read_text()) if path.exists() else []
    event="boot"
    while True:
        history.append("Input: "+event)
        reply=generate(tok,model,history,args.temperature,preferences)
        print("\nBox:",reply or "(empty generation)")
        if reply:
            history.append("Box: "+reply)
        history=history[-40:]
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(history,indent=2))
        tmp.replace(path)
        while True:
            choice=input("[+] yes/good  [-] no/bad  [Enter] idle  [q] quit: ").strip()
            if choice in ("+","-","","q"): break
        if choice=="q": break
        event={"+":"positive","-":"negative","":"idle"}[choice]
        # A yes/no answer to a question is not automatically a reward.
        if choice in ("+","-") and reply and not reply.rstrip().endswith("?"):
            preferences.update(reply,1 if choice=="+" else -1)
        with (ROOT/"feedback.jsonl").open("a") as f:
            f.write(json.dumps({"history":history,"feedback":event})+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train")
    t.add_argument("--base",default=BASE)
    t.add_argument("--steps",type=int,default=600)
    t.add_argument("--batch",type=int,default=4)
    t.add_argument("--lr",type=float,default=3e-5)
    t.add_argument("--resume",action="store_true")
    p=sub.add_parser("play")
    p.add_argument("--base",default=BASE)
    p.add_argument("--temperature",type=float,default=0.72)
    args=parser.parse_args()
    {"train":train,"play":play}[args.command](args)
