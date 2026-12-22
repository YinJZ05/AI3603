"""Encode full 20 Hz FFV1 captures and check decoded frame counts."""
import json
import subprocess
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe, read_frames
from scripts.compare_safety import import_round, measure

out = Path("results/stage_b/hd28")


def encode(src, seed):
    ff = get_ffmpeg_exe()
    video = out/f"map_{seed}.mp4"
    avi = src/str(seed)/f"ticks_{seed}.avi"
    args = [ff,"-hide_banner","-loglevel","error","-xerror"]
    # Keep long runs inside GitHub's single-file limit.
    rate = ["-maxrate","600k","-bufsize","2400k"] if avi.stat().st_size>450_000_000 else []
    subprocess.run(args+["-y","-i",str(avi),"-an","-c:v","libx264","-crf","16",
                        "-preset","fast"]+rate+["-pix_fmt","yuv420p","-movflags","+faststart",str(video)],check=True)
    m = measure(out,seed)["m"]
    with np.load(out/f"student_{seed}.npz") as z:
        tr = json.loads(str(z["meta"]))["trace"]
        assert z["frames"].shape[1:]==(64,64,3)
    frames = read_frames(str(video), input_params=["-xerror"])
    metadata = next(frames)
    assert metadata["size"]==(256,256) and metadata["fps"]==20
    count = sum(1 for frame in frames)
    assert count==m["ticks"]
    m.update(frames=count,seconds=count/20,fps=20,render_size=256,input_size=64,
             overrides=dict(Counter(r.get("override") for r in tr if r.get("override"))),
             pickups=[int(r["ticks"]) for a,r in zip(tr,tr[1:]) if r["log"]>a["log"]])
    m.pop("events")
    print(seed,m)
    return m


if __name__=="__main__":
    src = Path(sys.argv[1])
    import_round(src,out)
    metrics = {s:encode(src,s) for s in (2006,2009)}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
