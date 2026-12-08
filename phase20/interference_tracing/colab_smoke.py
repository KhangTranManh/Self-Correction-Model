"""Exercise Colab CLI execution and artifact retrieval on a CUDA runtime."""

import json
from pathlib import Path
from platform import python_version

import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Colab did not provide a CUDA device")
    device = torch.device("cuda:0")
    with torch.inference_mode():
        matrix = torch.arange(16, device=device, dtype=torch.float16).view(4, 4) / 16
        result = matrix @ torch.eye(4, device=device, dtype=torch.float16)
        torch.cuda.synchronize(device)
        if not torch.equal(matrix, result):
            raise RuntimeError("The FP16 CUDA result differs from the identity product")
    properties = torch.cuda.get_device_properties(device)
    report = {"check": "cuda_fp16_identity", "passed": True, "gpu": properties.name,
              "memory_bytes": properties.total_memory, "python": python_version(),
              "torch": torch.__version__, "cuda": torch.version.cuda}
    output = Path("/content/phase20-colab-smoke.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
