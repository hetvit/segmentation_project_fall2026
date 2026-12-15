"""From repo root: python hetviP/baysor_grid.py > grid.csv
Use --existing DIR to score saved runs. Baysor 0.9.0, 2D, no prior.
Cells are counted if represented in the nonblank core. Pair disagreement
is relative to Cellpose on jointly assigned transcripts, not ground truth.
"""
import argparse, collections, csv, statistics, subprocess, sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--existing", type=Path)
args = parser.parse_args()
root = args.existing or Path("results/baysor_scale_grid")
binary = "tools/baysor-0.9.0-macos-arm64/bin/baysor"
if not args.existing:
    root.mkdir(parents=True, exist_ok=False)
writer = csv.writer(sys.stdout)
writer.writerow("region scale_um core_nonblank cells median_tx capture_pct under5_pct mixed_pct T_fib_pct split_pairs_pct merged_pairs_pct".split())

def rows(path):
    with open(path, newline="") as f:
        yield from csv.DictReader(f)

# T, B, epithelial, fibroblast, endothelial, macrophage
markers = [set(x.split()) for x in [
    "CD3E CD3D CD3G TRAC", "CD19 MS4A1 CD79A", "KRT8 PERP",
    "COL1A2 COL3A1", "PECAM1 VWF", "CD163 C1QA C1QB C1QC"]]

def pairs(counts):
    return sum(v*(v-1) for v in counts.values())

for region in ["stem_immunity", "tumor_epithelium", "stroma"]:
    source = Path("hetviT/Proseg/shared_regions") / f"{region}_transcripts.csv"
    core = {r["transcript_id"]: r for r in rows(source)
            if r["in_core"] == "True" and not r["gene"].startswith("Blank")}
    for scale in [3, 5, 7]:
        prefix = "" if region == "stem_immunity" else region + "_"
        out = root / f"{prefix}s{scale}"
        if not args.existing:
            subprocess.run([binary, "run", "-x", "global_x", "-y", "global_y",
                "-g", "gene", "-m", "3", "-s", str(scale), "--scale-std", "100%",
                "--iters", "500", "--n-clusters", "1", "--threads", "16",
                "-o", out, source], check=True, stdout=sys.stderr)
        cells = collections.defaultdict(list)
        seen = set()
        prior, inferred, joint = [collections.Counter() for _ in range(3)]
        for row in rows(out / "segmentation.csv"):
            tid = row["transcript_id"]
            if tid not in core:
                continue
            if tid in seen or core[tid]["gene"] != row["gene"]:
                raise ValueError(f"Duplicate or mismatched transcript {tid}")
            seen.add(tid)
            cell = row["cell"]
            ref = core[tid]["cellpose_segmentation"]
            if cell in ("", "0", "cell_0") or row["is_noise"] != "false":
                continue
            cells[cell].append(row["gene"])
            if ref != "0":
                prior[ref] += 1
                inferred[cell] += 1
                joint[ref, cell] += 1
        if len(core) != len(seen):
            raise ValueError(f"Missing core transcripts in {out}")
        sizes = list(map(len, cells.values()))
        mixed = t_fib = 0
        for genes in cells.values():
            hits = [not group.isdisjoint(genes) for group in markers]
            mixed += any(hits[i] and hits[j] for i,j in
                         [(0,2),(0,1),(0,3),(2,3),(2,5),(2,4)])
            t_fib += hits[0] and hits[3]
        fractions = [sum(sizes)/len(core), sum(v < 5 for v in sizes)/len(cells),
                     mixed/len(cells), t_fib/len(cells),
                     1-pairs(joint)/pairs(prior), 1-pairs(joint)/pairs(inferred)]
        writer.writerow([region, scale, len(core), len(cells), statistics.median(sizes),
                         *[round(100*x, 3) for x in fractions]])
