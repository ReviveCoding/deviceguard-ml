"""Freeze follow-up E7 inputs in a new private manifest before running their stage."""
import argparse
import hashlib
import json
import os
from pathlib import Path

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def published(root,name):
    start=json.loads((root/"start.json").read_bytes())
    if start["mode"]!="run":
        raise ValueError("Manual follow-up requires a production E7 attempt")
    terminal=json.loads((root/"terminal.json").read_bytes())
    if terminal["status"]!="complete" or terminal["outputs"][name]!=digest(root/name):
        raise ValueError("Published E7 artifact failed verification")
    return root/name

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=Path(__file__).resolve().parents[1]/"docs/E7_INPUTS.json")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--recipe-dir",type=Path)
    parser.add_argument("--export-dir",type=Path)
    parser.add_argument("--fixtures",type=Path)
    parser.add_argument("--device-trace",type=Path)
    parser.add_argument("--linked",type=Path)
    parser.add_argument("--research-schedule",choices=("EN_early_dates","KO_older_cal_policy"))
    parser.add_argument("--scorer",default="S0")
    parser.add_argument("--warmup",type=int)
    parser.add_argument("--as-of",type=float)
    parser.add_argument("--review-cost",type=float)
    parser.add_argument("--delta",type=float)
    args=parser.parse_args()
    spec=json.loads(args.base.read_bytes())
    for item in spec["inputs"].values():
        item["path"]=str((args.base.parent/item["path"]).resolve())
    def bind(key,path):
        spec["inputs"][key]=dict(path=str(path.resolve()),sha256=digest(path))
    if args.recipe_dir:
        stage=json.loads((args.recipe_dir/"start.json").read_bytes()).get("stage")
        schedule={"research":"EN_early_dates","research-ko":"KO_older_cal_policy"}.get(stage)
        if not schedule or args.research_schedule not in (None,schedule) or spec.get("research_schedule",schedule)!=schedule:
            raise ValueError("Mixed research schedule in binding")
        spec["research_schedule"]=schedule
        spec["inputs"].pop("frozen_recipe_30",None)
        bind("frozen_recipe",published(args.recipe_dir,"frozen_7.joblib"))
        if (args.recipe_dir/"frozen_30.joblib").is_file():
            bind("frozen_recipe_30",published(args.recipe_dir,"frozen_30.joblib"))
    if args.export_dir:
        bind("export",published(args.export_dir,"export.json"))
    if args.fixtures:
        bind("fixtures",args.fixtures)
    if args.device_trace:
        bind("device_trace",args.device_trace)
    if args.linked:
        if any(v is None for v in (args.warmup,args.as_of,args.delta,args.review_cost)):
            parser.error("linked input requires warmup, as-of, delta and review-cost")
        bind("linked",args.linked)
        expected=args.research_schedule or spec.get("research_schedule")
        if not expected or spec.get("research_schedule",expected)!=expected:
            raise ValueError("Confirmation requires a matching bound research schedule")
        spec["confirmation"]=dict(expected_schedule=expected,warmup=args.warmup,as_of=args.as_of,delta=args.delta,review_cost=args.review_cost)
    spec["scorer"]=args.scorer
    with open(args.out,"x",opener=lambda p,f:os.open(p,f,0o600)) as f:
        json.dump(spec,f,sort_keys=True,indent=2)
        f.write("\n")

if __name__=="__main__":
    main()
