"""Materialize a frozen scorer with Colab output paths and durable launch files."""
import argparse
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import zlib

from phase24.prepare import check, digest, read
from phase25.prepare import freeze


def prepare(root):
    script=(root/"kaggle/pilot_gpu.py").read_text(encoding="utf8")
    blob=re.search(r"b64decode\('([^']+)'\)",script)[1]
    data=json.loads(zlib.decompress(base64.b64decode(blob)))
    plan=read(root/"plan.json")
    check(data["plan.json"].encode()==(root/"plan.json").read_bytes()
          and sha256(data["score.py"].encode()).hexdigest()==plan["collector"]
          and sha256(data["inputs.jsonl"].encode()).hexdigest()==plan["inputs"],"unchanged frozen scorer and inputs")
    remote=f"/content/phase27-{root.name}"
    script=script.replace("/kaggle/temp",remote+"/work").replace("/kaggle/working",remote+"/raw")
    hook=(
        f'Path("{remote}/raw").mkdir(parents=True,exist_ok=True)\n'
        'subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],check=True)\n'
        'print(f"Colab runtime Python {sys.version}",flush=True)\n'
    )
    script=script.replace("Path('/content/",hook+"Path('/content/",1)
    if root.name!="27c":
        anchor="(work / 'constraints.txt')"
        reuse=(
            "prior=next((p for base in ('phase27-27c','phase27-27c-resume','phase27-27-colab-parity') "
            "for p in (Path('/content')/base/'work').glob('*/snapshot') "
            "if len(list(p.glob('pytorch_model-*.bin')))==2),None)\n"
            "if prior is not None:\n"
            "    (work/'snapshot').symlink_to(prior,target_is_directory=True)\n"
        )
        script=script.replace(anchor,reuse+anchor,1)
    compile(script,"colab_runner.py","exec")
    path=root/"colab_runner.py"
    encoded=script.replace("\n",os.linesep).encode()
    freeze(root/"colab-bundle.json",dict(remote=remote,runner=sha256(encoded).hexdigest(),
                                       plan=digest(root/"plan.json"),
                                       scorer=plan["collector"],inputs=plan["inputs"]))
    path.write_bytes(encoded)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    prepare(p.parse_args().run)
