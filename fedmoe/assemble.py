"""Verify and install complete BF16 expert rows into a standard Qwen snapshot."""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

BASE = json.loads(Path(__file__).with_name("base.json").read_text())
DEFAULT_SITE = "site_a"
DEPLOYMENTS = {"site_a": ["shared", "private_a"], "site_b": ["shared", "private_b"]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_site(value):
    require(isinstance(value, str) and value in DEPLOYMENTS, "Choose site_a or site_b")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(components):
    return hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()


def fetch(source, names):
    if source.get("local_path"):
        path = Path(source["local_path"]).expanduser().resolve(strict=True)
        require(path.is_dir(), "Expected a local snapshot directory")
        return path
    revision = source.get("revision") or ""
    require(source.get("model") and re.fullmatch("[0-9a-f]{40}", revision),
            "Supply an explicit local_path or a model with an immutable revision")
    return Path(snapshot_download(source["model"], revision=revision, allow_patterns=list(names)))


def base_path(source):
    require(source.get("model") == BASE["base_model"] and
            source.get("revision") == BASE["base_revision"], "Unexpected Qwen base")
    root = fetch(source, BASE["base_files"])
    for name, digest in BASE["base_files"].items():
        require(sha(root / name) == digest, f"Invalid base file {name}")
    return root


def shapes(count):
    return {f"model.layers.{layer}.mlp.experts.{proj}": [count, *shape]
            for layer in BASE["layers"]
            for proj, shape in (("gate_up_proj", (1536, 2048)), ("down_proj", (2048, 768)))}


def descriptor(name, digest):
    lo, hi = (0, 88) if name == "shared" else (88, 128)
    return dict(file=name + ".safetensors", sha256=digest, rows=[lo, hi], tensors=shapes(hi-lo))


def components(source, deployment):
    wanted = DEPLOYMENTS[deployment]
    root = fetch(source, ["manifest.json", *(key + ".safetensors" for key in wanted)])
    manifest = json.loads((root / "manifest.json").read_text())
    require(all(manifest.get(k) == v for k, v in BASE.items()), "Incompatible base or packing")
    records = manifest["components"]
    require(set(wanted) <= set(records) <= {"shared", "private_a", "private_b"} and
            manifest["bundle"] == fingerprint(records), "Incomplete or mixed component set")
    require(source.get("bundle") == manifest["bundle"], "Missing or mismatched component bundle")
    expected = {site: pair for site, pair in DEPLOYMENTS.items() if set(pair) <= set(records)}
    require(manifest.get("deployments") == expected, "Invalid site-to-component mapping")
    loaded = {}
    for name in wanted:
        file = root / (name + ".safetensors")
        record = descriptor(name, sha(file))
        require(records[name] == record, f"Invalid component or site for {name}")
        tensors = load_file(file, device="cpu")
        require(set(tensors) == set(record["tensors"]), f"Unexpected keys in {name}")
        for key, value in tensors.items():
            require(value.dtype == torch.bfloat16 and list(value.shape) == record["tensors"][key],
                    f"Incorrect shape or dtype for {name}/{key}")
        loaded[name] = tensors
    return loaded, {key: records[key] for key in wanted}


def replacements(loaded):
    """Project packed rows onto the base checkpoint's individual expert keys."""
    for part, tensors in loaded.items():
        lo, hi = descriptor(part, "")["rows"]
        for layer in BASE["layers"]:
            prefix = f"model.layers.{layer}.mlp.experts."
            for expert in range(lo, hi):
                row = expert - lo
                gate, up = tensors[prefix + "gate_up_proj"][row].split(768, dim=0)
                down = tensors[prefix + "down_proj"][row]
                for proj, value in (("gate", gate), ("up", up), ("down", down)):
                    yield f"{prefix}{expert}.{proj}_proj.weight", value


def copy_unchanged(src, dst):
    # Copy-on-write where supported. A writable export never aliases the Hub cache.
    try:
        import fcntl
        with src.open("rb") as source, dst.open("xb") as target:
            fcntl.ioctl(target.fileno(), 0x40049409, source.fileno())
    except (OSError, ImportError):
        dst.unlink(missing_ok=True)
        shutil.copyfile(src, dst)


def projection_map(base, loaded, deployment):
    require(set(loaded) == set(DEPLOYMENTS[deployment]), "Expected shared and matching private experts")
    expected = {f"model.layers.{layer}.mlp.experts.{row}.{proj}_proj.weight"
                for layer in (46, 47) for row in range(128) for proj in ("gate", "up", "down")}
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    changes = {}
    for key, tensor in replacements(loaded):
        file = index[key]
        require(file in BASE["base_files"] and file.endswith(".safetensors"), "Invalid base index")
        require(key in expected, f"Duplicate or unexpected projection {key}")
        expected.remove(key)
        changes.setdefault(file, {})[key] = tensor
    require(not expected, "Incomplete projection set for the selected site")
    return changes


def render(base, dest, changes):
    for file in BASE["base_files"]:
        src, dst = base / file, dest / file
        if file not in changes:
            copy_unchanged(src, dst)
            require(sha(dst) == BASE["base_files"][file], f"Copy failed for {file}")
            continue
        weights = load_file(src, device="cpu")
        for key, tensor in changes[file].items():
            require(tensor.shape == weights[key].shape and tensor.dtype == weights[key].dtype,
                    f"Projection mismatch for {key}")
            weights[key] = tensor.clone()
        save_file(weights, dst, metadata={"format": "pt"})
        with safe_open(dst, framework="pt", device="cpu") as written:
            require(set(written.keys()) == set(weights), f"Missing keys in {file}")
            for key, expected in weights.items():
                actual = written.get_tensor(key)
                require(actual.dtype == expected.dtype and
                        torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
                        f"Export mismatch for {key}")
        del weights
    return {name: sha(dest / name) for name in BASE["base_files"]}


def assemble(base_source, source, deployment, output=None, cache=None):
    validate_site(deployment)
    loaded, records = components(source, deployment)
    base = base_path(base_source)
    changes = projection_map(base, loaded, deployment)
    binding = dict(deployment=deployment, digests={k: r["sha256"] for k, r in records.items()})
    key = fingerprint(dict(base=BASE, **binding))
    target = Path(output) if output else Path(cache or ".cache") / "assemblies" / key
    if output and target.exists():
        raise FileExistsError(f"Choose a fresh output directory: {target}")
    require(not target.resolve().is_relative_to(base.resolve()), "Output inside base snapshot")
    if source.get("local_path"):
        package = Path(source["local_path"]).expanduser().resolve()
        require(not target.resolve().is_relative_to(package), "Output inside component package")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as work:
            temp = Path(work) / "snapshot"
            temp.mkdir()
            files = render(base, temp, changes)
            (temp / "assembly.json").write_text(json.dumps(dict(key=key, files=files, **binding), indent=2))
            try:
                temp.rename(target)
            except OSError:
                if output or not target.is_dir():
                    raise
    receipt = json.loads((target / "assembly.json").read_text())
    require(receipt.get("key") == key and all(receipt.get(k) == v for k, v in binding.items())
            and set(receipt.get("files", {})) == set(BASE["base_files"]),
            "Incompatible cached assembly")
    require({p.name for p in target.iterdir()} == set(BASE["base_files"]) | {"assembly.json"},
            "Unexpected files in cached assembly")
    for name, digest in receipt["files"].items():
        require(sha(target / name) == digest, f"Damaged cached assembly file {name}")
        if name not in changes:
            require(digest == BASE["base_files"][name], f"Base file mismatch for {name}")
            continue
        # Check actual rows even when a stale cache has its own valid file hashes.
        with safe_open(target / name, framework="pt", device="cpu") as cached:
            for tensor_key, expected in changes[name].items():
                actual = cached.get_tensor(tensor_key)
                require(actual.dtype == expected.dtype and
                        torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
                        f"Wrong cached projection {tensor_key}")
    return target.resolve()


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", default=DEFAULT_SITE, choices=DEPLOYMENTS,
                        help="Complete site model to export (default: site_a)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/tapestry.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    validate_site(config.get("deployment", DEFAULT_SITE))
    assemble(config["models"]["generator"], config["components"], args.deployment, args.output)
