import argparse
import json
import random
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoint"
BASE = "roneneldan/TinyStories-8M"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONTEXT = 256

def prompt(history):
    return "A little box talks using two buttons. Positive means yes or approval. Negative means no or correction. Idle means no answer.\n" + "\n".join(history[-8:]) + "\nBox:"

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
    random.shuffle(rows)
    val, rows = rows[:4],rows[4:]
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
                v = model(**batch(val,tok)).loss.item()
            model.train()
            print(f"{step}/{args.steps} train={loss.item():.3f} validation={v:.3f}",flush=True)
        if step%100==0 or step==args.steps:
            model.save_pretrained(CKPT)
            tok.save_pretrained(CKPT)

@torch.inference_mode()
def generate(tok,model,history):
    ids = tok.encode(prompt(history),add_special_tokens=False,return_tensors="pt").to(DEVICE)[:,-(CONTEXT-48):]
    out = model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=48,do_sample=True,temperature=0.85,top_p=0.9,repetition_penalty=1.12,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    reply = tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
    return re.split(r"\n|Box:|Input:",reply)[0].strip()

def play(args):
    tok,model=load(str(CKPT) if CKPT.exists() else args.base)
    model.eval()
    path=ROOT/"state.json"
    history=json.loads(path.read_text()) if path.exists() else []
    event="boot"
    while True:
        history.append("Input: "+event)
        reply=generate(tok,model,history)
        print("\nBox:",reply or "(empty generation)")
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
        with (ROOT/"feedback.jsonl").open("a") as f:
            f.write(json.dumps({"history":history,"feedback":event})+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train")
    t.add_argument("--base",default=BASE)
    t.add_argument("--steps",type=int,default=300)
    t.add_argument("--batch",type=int,default=4)
    t.add_argument("--lr",type=float,default=5e-5)
    t.add_argument("--resume",action="store_true")
    p=sub.add_parser("play")
    p.add_argument("--base",default=BASE)
    args=parser.parse_args()
    {"train":train,"play":play}[args.command](args)
