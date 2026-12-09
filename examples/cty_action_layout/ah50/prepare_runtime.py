from pathlib import Path
import hashlib
import shutil

run = Path(__file__).resolve().parent
src = Path("/workspace/openpi/cigai_train/rm03_117_120_ah10_d0p2/src")
original = src / "openpi/training/data_loader.py"
assert hashlib.sha256(original.read_bytes()).hexdigest() == "2244465e6072defb3e59bd00d40e0b6e42d573a57151bc7efa71042811c00750"
shutil.copytree(src, run / "runtime/src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
loader = run / "runtime/src/openpi/training/data_loader.py"
code = loader.read_text()
code = code.replace("if action_horizon != 10 or", "if action_horizon <= 0 or action_horizon != model_config.action_horizon or")
code = code.replace("requires horizon=10 and delay=+0.2s", "requires model and loader horizons to match and delay=+0.2s")
code = code.replace("tail_repeat_last=%s horizon=10", "tail_repeat_last=%s horizon=%s").replace("split, len(dataset), tail, last_offset,", "split, len(dataset), tail, action_horizon, last_offset,")
loader.write_text(code)
