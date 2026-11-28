"""Record nonsecret host capabilities; does not execute model/candidate code."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess


def probe(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return {'exit_code': result.returncode, 'stdout': result.stdout.strip(),
                'stderr': result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'error': type(error).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {'schema_version': 'p17_host_preflight_v1',
              'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
              'hostname': '<INFRA_HOST>', 'platform': platform.platform(),
              'python': platform.python_version(),
              'disk_free_bytes': shutil.disk_usage(args.output.parent).free,
              'gpu': probe(['nvidia-smi', '--query-gpu=name,memory.total,memory.used',
                            '--format=csv,noheader']),
              'docker': probe(['docker', 'version', '--format', '{{.Server.Version}}']),
              'model_inference_run': False, 'sandbox_certified': False}
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
