"""Bundle the I1 lock, audited manifests, and executable files for Colab."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..conflict_map.design import digest
from .i1_design import load_manifest


FILES = (
    "phase20/__init__.py", "phase20/conflict_map/__init__.py", "phase20/conflict_map/design.py",
    "phase20/conflict_map/run.py", "phase20/conflict_map/report.py", "phase20/interference_tracing/__init__.py",
    "phase20/interference_tracing/items.py", "phase20/interference_tracing/i1_protocol.md",
    "phase20/interference_tracing/i1_design.py", "phase20/interference_tracing/i1_run.py",
    "phase20/interference_tracing/i1_report.py", "phase20/interference_tracing/colab_i1.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest_path, audit_path = (args.input_dir / name for name in ("manifest.json", "audit.json"))
    manifest = load_manifest(manifest_path)
    if manifest["audit_sha256"] != digest(audit_path):
        raise ValueError("The audit differs from the I1 lock")
    files = {name: (root / name).read_bytes() for name in FILES}
    files.update({path.name: path.read_bytes() for path in (manifest_path, audit_path)})
    checksum_list = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items()))
    output = args.input_dir / "phase20-i1-pilot-v1.zip"
    pending = output.with_suffix(".zip.pending")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
        archive.writestr("SHA256SUMS", checksum_list)
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError("The newly written I1 bundle failed its ZIP check")
    pending.replace(output)
    print(f"Wrote {output} with SHA-256 {digest(output)}")


if __name__ == "__main__":
    main()
