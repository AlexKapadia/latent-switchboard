# same seed, old and new code: identical encoder?
import sys,torch,pickle,numpy as np
sys.path.insert(0,sys.argv[1]+"/src"); import eventjepa; assert eventjepa.__file__.startswith(sys.argv[1]),eventjepa.__file__
from eventjepa import eventlog_experiment as ex; from eventjepa.pretrain import build_objective,pretrain
s=pickle.load(open("/Users/kapadia/dev/JEPA Multi Agent Orchestration /runs/dev_eventlog/cache/bpic2012_ids.pkl","rb")); torch.set_num_threads(1)
c={"width":32,"depth":2,"dropout":.1,"tau":.99,"horizons":[1,2,3],"weights":[25,25,1],"augmentation":"low"}
for n in ("jepa","byol","jepa_shuffled_target"):
    o=build_objective(n,ex.make_encoder(s,c,0),s.scaler,c,s.train,len(s.activities),len(s.resources))
    r=pretrain(o,s.train,s.val,0,1e-3,max_epochs=1); print(n,float(sum(v.double().abs().sum() for v in r.encoder.state_dict().values())),r.history[0]["val_loss"])
