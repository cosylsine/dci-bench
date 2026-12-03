"""Record protected file hashes without changing the running experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "results/neuclirtech_zh_pilot_20261201"


def capture() -> dict:
    paths = set((ROOT / "dci_bench").rglob("*"))
    paths.update((ROOT / "pi-dci/scripts").rglob("*"))
    paths.update((ROOT / "scripts").glob("run_*.py"))
    paths.update((ROOT / "scripts").glob("launch_benchmark*.sh"))
    paths.update([ROOT / "configs/benchmark_v2.json", ROOT / "scripts/inspect_local_runtime.py"])
    hashes = {}
    for path in sorted(paths):
        if path.is_file():
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    env = dict(os.environ, SUDO_UID=str(ROOT.stat().st_uid), GIT_OPTIONAL_LOCKS="0")
    git = {}
    for name, arguments in (("status", ["status", "--porcelain=v1"]), ("diff", ["diff", "--binary"]),
                            ("staged_diff", ["diff", "--cached", "--binary"])):
        result = subprocess.run(["git", *arguments], cwd=ROOT, env=env, text=True, capture_output=True, check=True)
        git[name] = result.stdout
    pi = subprocess.run(["git", "status", "--porcelain=v1"], cwd=ROOT / "pi-dci", env=env,
                        text=True, capture_output=True, check=True)
    gpu = subprocess.run(["nvidia-smi"], text=True, capture_output=True, check=False)
    processes = subprocess.run(["ps", "aux"], text=True, capture_output=True, check=True)
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "protected_sha256": hashes,
            "git": git, "pi_dci_status": pi.stdout, "nvidia_smi": gpu.stdout + gpu.stderr,
            "ps_aux": processes.stdout,
            "tcp_listeners_proc": {name: Path("/proc/net", name).read_text() for name in ("tcp", "tcp6")},
            "ss_status": "ss -tlnp attempted; ss unavailable in this execution container",
            "result_directories": sorted(p.name for p in (ROOT / "results").iterdir() if p.is_dir())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("before", "after"))
    args = parser.parse_args()
    snapshot = capture()
    if args.phase == "after":
        before = json.loads((OUTPUT / "safety_before.json").read_text())
        old, new = before["protected_sha256"], snapshot["protected_sha256"]
        snapshot["comparison"] = {
            "added_protected": sorted(new.keys() - old.keys()),
            "deleted_protected": sorted(old.keys() - new.keys()),
            "changed_protected": sorted(p for p in old.keys() & new.keys() if old[p] != new[p]),
            "tracked_diff_unchanged": before["git"]["diff"] == snapshot["git"]["diff"],
            "staged_diff_unchanged": before["git"]["staged_diff"] == snapshot["git"]["staged_diff"],
            "pi_dci_status_unchanged": before["pi_dci_status"] == snapshot["pi_dci_status"],
        }
    path = OUTPUT / f"safety_{args.phase}.json"
    with path.open("x") as handle:
        json.dump(snapshot, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"path": str(path), "protected_files": len(snapshot["protected_sha256"]),
                      "comparison": snapshot.get("comparison")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
