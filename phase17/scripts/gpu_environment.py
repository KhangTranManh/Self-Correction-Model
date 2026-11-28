"""CPU package checks and Docker-observed immutable container proof."""
import json
import socket
import subprocess
import sys
from importlib.metadata import distributions, version
from gpu_bootstrap import BOOT, digest


def package_inventory():
    return sorted((d.metadata['Name'], d.version) for d in distributions())


def verify_packages(cuda):
    if sys.version_info[:2] != (3,12): raise ValueError('require image Python 3.12')
    if version('vllm') != '0.6.6' or version('torch').split('+')[0] != '2.5.1':
        raise ValueError('installed engine versions differ')
    if cuda != '12.4':
        raise ValueError('expected Torch CUDA 12.4 from PyPI metadata; stop and independently inspect immutable image inventory')


def container_proof(cli):
    pin = json.loads((BOOT/'runtime-image.json').read_text())
    # Default Docker hostname identifies this runner; only its digest is retained.
    data = json.loads(subprocess.check_output([str(cli),'inspect','--type','container',
                     socket.gethostname()], timeout=15))[0]
    if data['Image'] != pin['config_digest'] or data['Config']['Image'] != pin['image']:
        raise ValueError('actual running image differs from immutable pin')
    if data['HostConfig']['NetworkMode'] != 'none' or data['HostConfig']['ReadonlyRootfs'] is not True:
        raise ValueError('runner must be networkless and read-only')
    return {'runtime_image':pin['image'], 'actual_image_id':data['Image'],
            'container_launch_sha256':digest(data),
            'installed_distribution_sha256':digest(package_inventory())}


if __name__=='__main__':
    import torch
    verify_packages(torch.version.cuda)
    print(json.dumps({'python':sys.version, 'vllm':version('vllm'), 'torch':version('torch'),
                      'torch_cuda':torch.version.cuda, 'installed_distributions':package_inventory()}))
