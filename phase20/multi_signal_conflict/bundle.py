"""Prepare the locked MSC pilot bundle and detached Colab launcher."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..interference_tracing.i1_bundle import FILES
from .colab import NAME
from .design import locked


START = """from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import subprocess
import sys

base = Path('/content')
name = 'phase20-msc-a4-v1'
bundle = base / f'{name}.zip'
assert sha256(bundle.read_bytes()).hexdigest() == '@HASH@'
pidfile = base / f'{name}.pid'
assert not pidfile.exists(), pidfile
launcher = base / f'{name}-launcher.py'
with ZipFile(bundle) as archive:
    launcher.write_bytes(archive.read('phase20/multi_signal_conflict/colab.py'))
with (base / f'{name}-launcher.log').open('ab') as log:
    process = subprocess.Popen([sys.executable, '-u', str(launcher)], start_new_session=True,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
pidfile.write_text(str(process.pid))
print(f'Started {name} with PID {process.pid}')
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    locked(args.input / "manifest.json", args.input / "audit.json")
    root = Path(__file__).resolve().parents[2]
    modules = tuple(f"phase20/multi_signal_conflict/{name}" for name in
                    ("__init__.py", "a4_confirmation_protocol.md", "colab.py", "design.py", "protocol.md", "protocol_t4.md",
                     "protocol_vast.md", "report.py", "run.py", "vast_worker.py"))
    names = (*FILES, *modules, "phase19/rule_binding_items.py", "phase20/interference_tracing/i1_filler.py")
    sources = {name: (root / name).read_bytes() for name in names}
    sources.update({name: (args.input / name).read_bytes() for name in ("manifest.json", "audit.json")})
    output = args.input / f"{NAME}.zip"
    pending = output.with_suffix(".zip.pending")
    with ZipFile(pending, "w", ZIP_DEFLATED) as archive:
        for name, data in sorted(sources.items()):
            archive.writestr(name, data)
        archive.writestr("SHA256SUMS", "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(sources.items())))
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError("The MSC bundle failed its ZIP check")
    pending.replace(output)
    checksum = sha256(output.read_bytes()).hexdigest()
    (args.input / "start-detached.py").write_text(START.replace("@HASH@", checksum), encoding="utf-8", newline="\n")
    print(f"Saved {output} with SHA-256 {checksum}")


if __name__ == "__main__":
    main()
