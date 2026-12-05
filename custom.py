"""Train a compact Llama-style model from scratch, then specialize for the box."""
import argparse
import json
import math
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from personality import dialogues, confidence_label, update_confidence
from feedback import Preferences

ROOT=Path(__file__).resolve().parent
WORK=ROOT/"custom-work"
SPECIAL=["<pad>","<unk>","<bos>","<eos>","<box>","<boot>","<yes>","<no>","<idle>","<curious>","<unsure>","<confident>"]
EVENT={"boot":"<boot>","positive":"<yes>","negative":"<no>","idle":"<idle>"}
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
BLOCK=256

def prepare(args):
    from datasets import load_dataset
    import numpy as np
    WORK.mkdir(exist_ok=True)
    ds=load_dataset("roneneldan/TinyStories",split="train",streaming=True)
    validation=load_dataset("roneneldan/TinyStories",split="validation",streaming=True)
    tok=Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator((x["text"] for x in ds.take(20000)),trainers.BpeTrainer(vocab_size=2048,special_tokens=SPECIAL,initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(WORK/"tokenizer.json"))
    for name,source,budget in [("train",ds,args.tokens),("val",validation,min(500000,max(10000,args.tokens//50)))]:
        total=0
        with (WORK/(name+".bin")).open("wb") as f:
            for row in source:
                ids=[tok.token_to_id("<bos>")]+tok.encode(row["text"]).ids+[tok.token_to_id("<eos>")]
                np.asarray(ids[:budget-total],dtype="<u2").tofile(f)
                total+=min(len(ids),budget-total)
                if total>=budget: break
        if total<budget: print("Dataset exhausted at",total)
        print(name,total,"tokens",flush=True)

def tokenizer():
    return Tokenizer.from_file(str(WORK/"tokenizer.json"))

def new_model(tok):
    return LlamaForCausalLM(LlamaConfig(vocab_size=tok.get_vocab_size(),hidden_size=384,intermediate_size=1024,num_hidden_layers=8,num_attention_heads=6,num_key_value_heads=2,max_position_embeddings=512,tie_word_embeddings=True,rms_norm_eps=1e-5,bos_token_id=tok.token_to_id("<bos>"),eos_token_id=tok.token_to_id("<eos>"),pad_token_id=tok.token_to_id("<pad>"),attention_bias=False,mlp_bias=False,use_cache=False)).to(DEVICE)

def amp():
    return torch.autocast("cuda",dtype=torch.float16,enabled=DEVICE=="cuda")

def save(model,opt,scaler,step,name):
    path=WORK/name
    path.mkdir(exist_ok=True)
    model.save_pretrained(path)
    temp=path/"resume.tmp"
    torch.save({"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"step":step,"rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if DEVICE=="cuda" else None},temp)
    temp.replace(path/"resume.pt")

def restore(path,model,opt,scaler):
    checkpoint=torch.load(path/"resume.pt",map_location="cpu",weights_only=True)
    opt.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint["scaler"])
    torch.set_rng_state(checkpoint["rng"])
    if DEVICE=="cuda" and checkpoint["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return checkpoint["step"]

def pretrain(args):
    import numpy as np
    tok=tokenizer()
    path=WORK/"base"
    if args.resume:
        model=LlamaForCausalLM.from_pretrained(path).to(DEVICE)
    else:
        model=new_model(tok)
    model.config.use_cache=False
    print("Parameters:",sum(p.numel() for p in model.parameters()),"device:",DEVICE,flush=True)
    data={k:np.memmap(WORK/(k+".bin"),dtype="<u2",mode="r") for k in ("train","val")}
    if any(len(x)<=BLOCK+1 for x in data.values()): raise ValueError("Not enough prepared tokens")
    def batch(split):
        a=data[split]
        idx=torch.randint(0,len(a)-BLOCK-1,(args.batch,)).tolist()
        x=torch.tensor(np.stack([a[i:i+BLOCK] for i in idx]).astype("int64"),device=DEVICE)
        return x
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    scaler=torch.amp.GradScaler("cuda",enabled=DEVICE=="cuda")
    start=restore(path,model,opt,scaler) if args.resume else 0
    if start>=args.steps: raise SystemExit("Already reached requested steps. Increase --steps.")
    model.train()
    clock=time.monotonic()
    for step in range(start+1,args.steps+1):
        rate=args.lr*min(1,step/100)*(0.1+0.9*(1+math.cos(math.pi*step/args.steps))/2)
        for group in opt.param_groups: group["lr"]=rate
        opt.zero_grad(set_to_none=True)
        with amp():
            x=batch("train")
            loss=model(x,labels=x).loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        scaler.step(opt)
        scaler.update()
        if step==1 or step%100==0 or step==args.steps:
            model.eval()
            with torch.no_grad(),amp():
                val=sum(model(x,labels=x).loss.item() for x in [batch("val") for _ in range(8)])/8
            model.train()
            speed=(step-start)*args.batch*BLOCK/max(.01,time.monotonic()-clock)
            print(f"{step}/{args.steps} loss={loss.item():.3f} val={val:.3f} tokens/s={speed:.0f}",flush=True)
        if step%args.save_every==0 or step==args.steps:
            save(model,opt,scaler,step,"base")

def dialogue_ids(tok,history,confidence):
    text="<bos>"+ "<"+confidence_label(confidence)+">"
    for line in history:
        if line.startswith("Input: "): text+=EVENT[line[7:]]
        elif line.startswith("Box: "): text+="<box>"+line[5:]+"<eos>"
    return tok.encode(text+"<box>").ids

def tune(args):
    import numpy as np
    tok=tokenizer()
    model=LlamaForCausalLM.from_pretrained(WORK/"base").to(DEVICE)
    model.config.use_cache=False
    train,val=dialogues()
    # Optional independently authored additional examples, never template expansion.
    extra=ROOT/"custom-dialogue.jsonl"
    if extra.exists():
        train.extend(json.loads(s) for s in extra.read_text().splitlines() if s.strip())
    replay=np.memmap(WORK/"train.bin",dtype="<u2",mode="r")
    rng=random.Random(42)
    def batch(rows):
        pairs=[]
        for row in rows:
            r=tok.encode(row["reply"]+"<eos>").ids[:BLOCK-8]
            p=dialogue_ids(tok,row["history"],row.get("confidence",0))[-(BLOCK-len(r)):]
            pairs.append((p+r,[-100]*len(p)+r))
        width=max(len(x) for x,y in pairs)
        pad=tok.token_to_id("<pad>")
        x=torch.tensor([a+[pad]*(width-len(a)) for a,b in pairs],device=DEVICE)
        y=torch.tensor([b+[-100]*(width-len(b)) for a,b in pairs],device=DEVICE)
        mask=torch.tensor([[1]*len(a)+[0]*(width-len(a)) for a,b in pairs],device=DEVICE)
        return dict(input_ids=x,labels=y,attention_mask=mask)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    scaler=torch.amp.GradScaler("cuda",enabled=DEVICE=="cuda")
    best=float("inf")
    stale=0
    for step in range(1,args.steps+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        with amp():
            loss=model(**batch(rng.choices(train,k=args.batch))).loss
            i=rng.randrange(len(replay)-BLOCK)
            x=torch.tensor(replay[i:i+BLOCK].astype("int64"),device=DEVICE).unsqueeze(0)
            language=model(x,labels=x).loss
            total=loss+0.5*language
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        scaler.step(opt)
        scaler.update()
        if step==1 or step%25==0 or step==args.steps:
            model.eval()
            with torch.no_grad(),amp():
                v=sum(model(**batch(val[i:i+4])).loss.item()*len(val[i:i+4]) for i in range(0,len(val),4))/len(val)
            print(f"{step}/{args.steps} dialogue={loss.item():.3f} language={language.item():.3f} val={v:.3f}",flush=True)
            if v<best:
                best,stale=v,0
                model.save_pretrained(WORK/"box")
            else:
                stale+=1
                if stale>=4: break

@torch.inference_mode()
def generate(model,tok,ids,args):
    x=torch.tensor([ids[-(BLOCK-64):]],device=DEVICE)
    stop=[tok.token_to_id(s) for s in SPECIAL]
    out=model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=64,do_sample=True,temperature=args.temperature,top_p=.92,repetition_penalty=1.12,eos_token_id=stop,pad_token_id=tok.token_to_id("<pad>"),use_cache=True)
    return tok.decode(out[0,x.shape[1]:].tolist(),skip_special_tokens=True).strip()

def sample(args):
    tok=tokenizer()
    model=LlamaForCausalLM.from_pretrained(WORK/"base").to(DEVICE).eval()
    for seed in ["Once upon a time","I wonder why","The little robot","One day"]:
        print(seed+generate(model,tok,tok.encode("<bos>"+seed).ids,args))

def play(args):
    tok=tokenizer()
    model=LlamaForCausalLM.from_pretrained(WORK/"box").to(DEVICE).eval()
    path=WORK/"state.json"
    state=json.loads(path.read_text()) if path.exists() and not args.reset else {}
    history=state.get("history",[])
    confidence=state.get("confidence",0.)
    pp=WORK/"preferences.json"
    if args.reset: pp.unlink(missing_ok=True)
    pref=Preferences(pp)
    event="boot"
    while True:
        history.append("Input: "+event)
        candidates=[generate(model,tok,dialogue_ids(tok,history,confidence),args) for _ in range(args.candidates)]
        recent={x[5:].casefold() for x in history if x.startswith("Box: ")}
        valid=[x for x in candidates if x and x.casefold() not in recent]
        reply=max(valid,key=pref.score) if valid else ""
        print("Box:",reply or "[no new thought]")
        if reply: history.append("Box: "+reply)
        history=history[-40:]
        while True:
            c=input("[+] yes/good  [-] no/bad  [Enter] idle  [q] quit: ").strip()
            if c in ("+","-","","q"): break
        if c!="q":
            event={"+":"positive","-":"negative","":"idle"}[c]
            confidence=update_confidence(confidence,event,reply)
            if c in ("+","-") and reply and not reply.endswith("?"): pref.update(reply,1 if c=="+" else -1)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(history=history,confidence=confidence)))
        tmp.replace(path)
        if c=="q": break

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("prepare")
    a.add_argument("--tokens",type=int,default=20000000)
    for name,steps,lr in [("pretrain",10000,3e-4),("tune",200,5e-5)]:
        a=sub.add_parser(name)
        a.add_argument("--steps",type=int,default=steps)
        a.add_argument("--batch",type=int,default=8)
        a.add_argument("--lr",type=float,default=lr)
        if name=="pretrain":
            a.add_argument("--resume",action="store_true")
            a.add_argument("--save-every",type=int,default=500)
    for name in ("sample","play"):
        a=sub.add_parser(name)
        a.add_argument("--temperature",type=float,default=.8)
        if name=="play":
            a.add_argument("--candidates",type=int,choices=[1,2,3],default=2)
            a.add_argument("--reset",action="store_true")
    args=p.parse_args()
    globals()[args.cmd](args)
if __name__=="__main__":
    main()
