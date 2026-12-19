"""Pin Hub references and make local overrides explicit."""
import hashlib
import os
from pathlib import Path
import re


def resolve_model(cfg):
    if cfg.get("local_path"):
        root = Path(cfg["local_path"]).expanduser().resolve(strict=True)
        hashes = cfg.get("sha256", {})
        if not root.is_dir() or not hashes:
            raise ValueError("A local model needs a sha256 mapping for its files")
        files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        if files != set(hashes):
            raise ValueError("Local model file inventory mismatch")
        for name in files:
            with (root / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                    raise ValueError(f"Local model digest mismatch for {name}")
        return str(root), None
    name, revision = cfg["model"], cfg.get("revision", "")
    if variable := cfg.get("namespace_env"):
        namespace = os.environ.get(variable, "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", namespace):
            raise ValueError(f"Set {variable} to the Hub publisher of {name}")
        name = f"{namespace}/{name}"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name) or Path(name).exists():
        raise ValueError(f"Expected an unshadowed Hub model ID, got {name}")
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Pin {name} to an immutable revision")
    return name, revision
