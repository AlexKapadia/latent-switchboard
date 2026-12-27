# which search runs started before / after the change to shared files (20:34:02 CET = 19:34:02 UTC)
import json,datetime as dt,collections
O="runs/dev_eventlog/"; change=dt.datetime(2026,12,27,19,34,2,tzinfo=dt.timezone.utc)
marker={}
for l in open(O+"train_log.jsonl"):
    r=json.loads(l); marker[r["model"]]="val_target_variance" in r
end={}
for l in open(O+"results.jsonl"):
    r=json.loads(l)
    if r["stage"]=="search": end[r["job"]]=(dt.datetime.fromisoformat(r["timestamp"]),r["wall_seconds"])
c=collections.Counter(); out=[]
for l in open(O+"details.jsonl"):
    d=json.loads(l)
    if d["stage"]!="search": continue
    e,w=end[d["job"]]; s=e-dt.timedelta(seconds=w); side="before" if e<change else "after" if s>change else "during"
    m=d["record"].get("model"); code="n/a" if d["method"] not in("jepa_probe","jepa_random_predictor","jepa_shuffled_target","regulariser_only","jepa_sigreg","byol_probe") else "new" if marker[m] else "old"
    c[side,code]+=1; out.append({"job":d["job"],"dataset":d["dataset"],"source":d["source"],"input":d["input"],"method":d["method"],"config_id":d["config_id"],"labels":d["labels"],"started_utc":s.isoformat(timespec="seconds"),"side":side,"code_loaded":code})
json.dump({"change_utc":change.isoformat(),"counts":{" / ".join(k):v for k,v in c.items()},"runs":out},open(O+"code_change_sides.json","w"),indent=1); print(dict(c))
