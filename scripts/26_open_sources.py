"""Open every work of paper/works.json at its source and write down what is found there:
paper/opened.json (title, authors, year, day, fingerprint of the text, and from works.json what we say
about it and how far it was read). Texts go to .cache/sources/.
    26_open_sources.py          opens what hasn't been opened yet
    26_open_sources.py --all    opens everything again"""
import json, sys

from stage7.sources import KEPT, PAPER, open_work, opened, works

if __name__ == "__main__":
    have, want, failed = opened(), works(), []
    for key, w in want.items():
        if "--all" not in sys.argv and key in have and (KEPT / f"{key}.txt").exists():
            continue
        try:
            have[key] = open_work(key, w)
        except Exception as e:
            failed.append(key)
            print(f"{key}: {type(e).__name__}: {e}", flush=True)
            continue
        h = have[key]
        print(f"{key}: {h['title']} | {h['authors'][0] if h['authors'] else '?'} +{len(h['authors']) - 1} | {h['year']} | {h['letters read']} letters", flush=True)
    # what we say about it, in our own words, comes from works.json
    ours = {k: {x: w[x] for x in ("read", "says", "used for") if x in w} for k, w in want.items()}
    (PAPER / "opened.json").write_text(json.dumps({k: have[k] | ours[k] for k in want if k in have}, indent=1, ensure_ascii=False) + "\n")
    sys.exit(f"{len(failed)} works could not be opened: {', '.join(failed)}" if failed else 0)
