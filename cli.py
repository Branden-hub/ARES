
#!/usr/bin/env python3
import argparse, json
from ares.core import SolverEngine

def main():
    ap = argparse.ArgumentParser(description="ARES — CLI")
    ap.add_argument("--plugin", required=True, help="Plugin key (see --list)")
    ap.add_argument("--params", default="{}", help="JSON dict of parameters")
    ap.add_argument("--text", default="", help="User text / objective")
    ap.add_argument("--list", action="store_true", help="List plugins and exit")
    args = ap.parse_args()

    eng = SolverEngine()
    if args.list:
        print(json.dumps(eng.available(), indent=2))
        return
    params = json.loads(args.params)
    res = eng.route(args.plugin, args.text, params)
    out = {"text": res.text, "data": res.data}
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
