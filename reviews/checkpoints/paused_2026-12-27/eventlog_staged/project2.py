# projection of search + final compute from the timing rows (one-epoch runs, configuration 1; JEPA at all sizes)
import json,sys,yaml,collections
sys.argv=["x"]; sys.path.insert(0,"scripts")
import run_eventlog as R; from eventjepa import eventlog_experiment as ex
d=[json.loads(l) for l in open("runs/dev_eventlog/details.jsonl")]; d=[x for x in d if x["stage"]=="timing"]
size={}; arm={}
for x in d:
    a=(x["dataset"],x["source"],x["input"],x["method"]); s=x["wall_seconds"]
    if x["cfg"] and a[2:]==("ids","jepa_probe"): size[a[0],x["cfg"]["width"],x["cfg"]["depth"]]=s
    if not x["cfg"] or (x["cfg"]["width"],x["cfg"]["depth"])==(32,2): arm[a]=s
def est(j):
    a=(j["log"],j["source"],j["input"],j["method"]); f=j["fractions"][0]
    if not j["cfg"]: return arm[a]*(f if a[3] in ("logreg_agg","gbt_agg") else 1)
    src=j["source"]; rel=size[src,j["cfg"]["width"],j["cfg"]["depth"]]/size[src,32,2]
    if a[3]=="random_encoder_probe": return arm[a]
    if a[3]=="supervised_scratch":
        n={"bpic2012":1534,"bpic2017":15162}[a[0]]; ep=j["training"]["supervised"]["max_epochs"]
        full=max(10,-(-n//256)); st=max(10,-(-int(n*f)//256)); return arm[a]*rel*ep*st/full
    return arm[a]*rel*j["training"]["pretrain"]["max_epochs"]
tot=collections.Counter()
arm.setdefault(("bpic2017","bpic2017","ids","gbt_agg"),900)
S=R.search_jobs(["bpic2012","bpic2017"])
for j in S: tot["search",j["log"]]+=est(j)
# final: average configuration of each arm, 4 new seeds for pretrained arms, 5 seeds x 3 fractions otherwise
by=collections.defaultdict(list)
for j in S: by[j["log"],j["source"],j["input"],j["method"],j["fractions"][0]].append(est(j))
for k,v in by.items(): tot["final",k[0]]+= (5 if k[3] in("supervised_scratch","random_encoder_probe") else 4)*sum(v)/len(v)
for a in R.arms(["bpic2012","bpic2017"]):
    if a[3] in ex.CLASSICAL: tot["final",a[0]]+=5*1.11*arm[a]
print("one-thread hours",{k:round(v/3600,2) for k,v in tot.items()},"total",round(sum(tot.values())/3600,1),"with 4 workers",round(sum(tot.values())/4/3600,2),"h (upper bound: every run uses all its epochs)")
print({k:round(v) for k,v in size.items()}); print({" ".join(k):round(v,1) for k,v in arm.items()})
json.dump({"one_thread_hours":sum(tot.values())/3600,"wall_hours_4_workers":sum(tot.values())/4/3600,"by_stage":{" ".join(k):v/3600 for k,v in tot.items()}},open("runs/dev_eventlog/projection.json","w"))
