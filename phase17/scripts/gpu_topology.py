"""Print a local Docker runner command; never starts containers or downloads."""
import argparse
import json
from pathlib import Path
import shlex
from gpu_bootstrap import ROOT, BOOT, filehash


def command(repo, model, outputs, docker_cli, docker_sha, sandbox, arguments, *, gpu):
    import re
    paths = [Path(p).resolve() for p in (repo, model, outputs, docker_cli)]
    repo, model, outputs, docker_cli = paths
    if any(',' in str(p) or not p.is_absolute() for p in paths): raise ValueError('absolute mount paths without commas required')
    if not (repo/'.git').is_dir(): raise ValueError('fresh standalone clone with .git directory required')
    if not outputs.is_relative_to(repo/'outputs'): raise ValueError('private outputs must be under ignored outputs/')
    if not re.fullmatch('sha256:[0-9a-f]{64}', sandbox): raise ValueError('sandbox image ID required')
    if not re.fullmatch('[0-9a-f]{64}', docker_sha) or filehash(docker_cli) != docker_sha:
        raise ValueError('reviewed static Docker CLI hash differs')
    if not model.is_dir() or not outputs.is_dir() or not (outputs/'runtime-tmp').is_dir():
        raise ValueError('model, outputs and runtime-tmp must exist')
    image = json.loads((BOOT/'runtime-image.json').read_text())['image']
    cmd = ['docker','run','--rm','--pull','never','--platform','linux/amd64','--network','none',
           '--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
           '--pids-limit','1024','--ipc','private','--shm-size','1g',
           '--tmpfs','/tmp:rw,nosuid,nodev,size=1g','--workdir',str(repo),
           '--mount',f'type=bind,src={repo},dst={repo},readonly',
           '--mount',f'type=bind,src={model},dst={model},readonly',
           '--mount',f'type=bind,src={repo / "outputs"},dst={repo / "outputs"}',
           '--mount',f'type=bind,src={docker_cli},dst=/usr/local/bin/docker,readonly',
           '--mount','type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock',
           '--env','HF_HUB_OFFLINE=1','--env','TRANSFORMERS_OFFLINE=1',
           '--env',f'P17_MODEL_DIR={model}','--env',f'P17_SANDBOX_IMAGE={sandbox}',
           '--env','P17_DOCKER_CLI=/usr/local/bin/docker',
           '--env',f'TMPDIR={outputs}/runtime-tmp','--env',f'HOME={outputs}',
           '--env',f'HF_HOME={outputs}/hf-cache', '--env','PYTHONDONTWRITEBYTECODE=1',
           '--entrypoint','python3']
    if gpu: cmd += ['--gpus','all']
    # Interactive launcher needs the operator pause/resume prompts.
    if 'phase17/scripts/gpu_launch.py' in arguments: cmd += ['-it']
    return cmd + [image, *arguments]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--outputs',type=Path,required=True)
    p.add_argument('--docker-cli',type=Path,required=True)
    p.add_argument('--docker-cli-sha256',required=True)
    p.add_argument('--sandbox-image',required=True)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    a=p.parse_args()
    args=a.arguments[1:] if a.arguments[:1] == ['--'] else a.arguments
    if not args: raise ValueError('explicit Python script/arguments required')
    print(shlex.join(command(ROOT,a.model_dir,a.outputs,a.docker_cli,a.docker_cli_sha256,
                             a.sandbox_image,args,gpu=a.gpu)))


if __name__=='__main__': main()
