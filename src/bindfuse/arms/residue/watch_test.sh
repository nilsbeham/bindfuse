#!/usr/bin/env bash
# watch_test.sh -- whole history + live follow for the test-set scoring run.
#
# run_test_v2.sh writes one driver log plus a SEPARATE timestamped log per model,
# created only when that model starts. A plain `tail -F logs/test_v2_*.log`
# expands the glob once at launch and would therefore never show epoch 13 or 50.
# This discovers new logs as they appear, prints everything already written, then
# follows. Ctrl-C stops watching; it does NOT stop the run.
cd "$(dirname "$0")" || exit 1
exec env/bin/python - "$@" <<'PY'
import glob, os, sys, time

seen = {}          # path -> bytes consumed
FINAL = "all done. summarise with:"
def tag(p):
    b = os.path.basename(p)[len("test_v2_"):-len(".log")]
    return "driver" if b == "driver" else b

def pump():
    done = False
    for p in sorted(glob.glob("logs/test_v2_*.log"), key=os.path.getmtime):
        try: size = os.path.getsize(p)
        except OSError: continue
        off = seen.get(p)
        if off is None:
            seen[p] = off = 0
            print(f"\n{'='*100}\n=== {tag(p)}  ({p})\n{'='*100}", flush=True)
        if size < off:                      # truncated/rotated -> reread
            seen[p] = off = 0
        if size == off:
            continue
        with open(p, "rb") as f:
            f.seek(off)
            data = f.read()
        seen[p] = off + len(data)
        text = data.decode("utf-8", "replace")
        pre = "" if tag(p) == "driver" else f"[{tag(p)}] "
        for line in text.splitlines():
            print(pre + line, flush=True)
        if FINAL in text:
            done = True
    return done

print("watching logs/test_v2_*.log -- history first, then live. Ctrl-C stops WATCHING, not the run.", flush=True)
try:
    while True:
        if pump():
            print("\n*** run finished. summarise with:\n"
                  "    env/bin/python harness/tools/summarise_test.py", flush=True)
            break
        time.sleep(2)
except KeyboardInterrupt:
    print("\n(stopped watching -- run continues in the background)", flush=True)
PY
