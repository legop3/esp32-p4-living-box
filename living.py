import argparse
import json
import random
import re
import math
from feedback import Preferences
from natural_dialogue import topic_words, rejected_context, overlap
from personality import dialogues, confidence_label, update_confidence
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoint-v5"
BASE = "roneneldan/TinyStories-8M"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONTEXT = 384

def prompt(history, confidence=0.0):
    return "I am a little electronic box. I think in words. I cannot see or hear. I like doing well. I feel "+confidence_label(confidence)+". Two buttons tell me yes or no, good or bad.\n" + "\n".join(history[-16:]) + "\nBox:"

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
        p = tok.encode(prompt(row["history"],row.get("confidence",0.0)), add_special_tokens=False)[-(CONTEXT-len(r)):]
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
    rows, val = dialogues()
    random.shuffle(rows)
    print(f"Training examples: {len(rows)}, validation: {len(val)}", flush=True)
    # Keep a frozen copy of the original language model for language-preserving replay.
    teacher = AutoModelForCausalLM.from_pretrained(args.base).to(DEVICE).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    replay = []
    seeds = ["I woke up and looked out the window.", "One day, a little girl found a strange box.", "I had a funny dream last night.", "The little robot sat on the table.", "Once there was a bird who wanted to fly.", "I wonder what would happen if", "A boy walked into the garden.", "I thought about my favorite things.", "There was a tiny house in the woods.", "The sky was dark and the wind was cold.", "I have a story to tell.", "My friend and I found something unusual."]
    with torch.no_grad():
        for seed in seeds:
            ids = tok.encode(seed,return_tensors="pt").to(DEVICE)
            out = teacher.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=80,do_sample=True,temperature=0.85,top_p=0.95,num_return_sequences=4,pad_token_id=tok.pad_token_id)
            replay.extend(x.detach().cpu() for x in out if x.numel()>8)
    best = float("inf")
    stale = 0
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr)
    model.train()
    for step in range(1,args.steps+1):
        opt.zero_grad(set_to_none=True)
        loss = model(**batch(random.sample(rows,k=min(args.batch,len(rows))),tok)).loss
        # Distill the base distribution on its own natural language, not the dialogue templates.
        r = random.choice(replay).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            target = teacher(r).logits[:,:-1].float().softmax(dim=-1)
        actual = model(r).logits[:,:-1].float().log_softmax(dim=-1)
        preserve = torch.nn.functional.kl_div(actual,target,reduction="none").sum(-1).mean()
        (loss + args.preserve*preserve).backward()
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
def generate(tok,model,history,temperature=0.80,preferences=None,avoid=None,fresh=False,confidence=0.0):
    avoid = set(avoid or ())
    context = rejected_context(history) if fresh else history
    ids = tok.encode(prompt(context,confidence),add_special_tokens=False,return_tensors="pt").to(DEVICE)[:,-(CONTEXT-64):]
    recent = {x[5:].strip().casefold() for x in history if x.startswith("Box: ")}
    candidates = []
    for _ in range(5):
        out = model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=64,min_new_tokens=4,do_sample=True,temperature=temperature,top_p=0.93,top_k=50,repetition_penalty=1.12,no_repeat_ngram_size=3,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        reply = tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
        reply = re.split(r"\n|Box:|Input:",reply)[0].strip()
        if reply and len(reply.split()) >= 3 and reply.casefold() not in recent:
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
        return 0.25*quality + 1.25*novelty + (preferences.score(reply) if preferences else 0) - 2.0*len(topic_words(reply)&avoid) - 0.35*overlap(reply,recent)
    clean = [r for r in candidates if not (topic_words(r)&avoid)]
    if fresh and avoid and not clean:
        return ""
    return max(clean or candidates,key=score)

def play(args):
    if not (CKPT / "config.json").exists():
        raise SystemExit("No trained V5 checkpoint. Run living.py train first.")
    tok,model=load(str(CKPT))
    model.eval()
    path=ROOT/"state-v5.json"
    preferences=Preferences(ROOT/"preferences-v5.json")
    state=json.loads(path.read_text()) if path.exists() else {}
    history=state.get("history",[])
    confidence=state.get("confidence",0.0)
    def save():
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"history":history,"confidence":confidence},indent=2))
        tmp.replace(path)
    event="boot"
    rejected=[]
    negative_streak=0
    cooldown=0
    while True:
        history.append("Input: "+event)
        avoid=set().union(*(topic_words(x) for x in rejected)) if rejected else set()
        reply=generate(tok,model,history,args.temperature,preferences,avoid if cooldown else None,cooldown>0,confidence)
        if not reply and cooldown:
            reply=generate(tok,model,history,args.temperature,preferences,avoid,True,confidence)
        if cooldown:
            cooldown-=1
            if not cooldown:
                rejected.clear()
        print("\nBox:",reply or "(empty generation)")
        if reply:
            history.append("Box: "+reply)
        history=history[-40:]
        save()
        while True:
            choice=input("[+] yes/good  [-] no/bad  [Enter] idle  [q] quit: ").strip()
            if choice in ("+","-","","q"): break
        if choice=="q": break
        event={"+":"positive","-":"negative","":"idle"}[choice]
        confidence=update_confidence(confidence,event,reply)
        save()
        if choice=="-" and reply and not reply.rstrip().endswith("?"):
            negative_streak+=1
            rejected.append(reply)
            rejected=rejected[-4:]
            if negative_streak>=2:
                cooldown=3
        elif choice=="+":
            negative_streak=0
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
    t.add_argument("--steps",type=int,default=180)
    t.add_argument("--batch",type=int,default=4)
    t.add_argument("--lr",type=float,default=3e-5)
    t.add_argument("--resume",action="store_true")
    t.add_argument("--preserve",type=float,default=0.5)
    p=sub.add_parser("play")
    p.add_argument("--base",default=BASE)
    p.add_argument("--temperature",type=float,default=0.80)
    args=parser.parse_args()
    {"train":train,"play":play}[args.command](args)
