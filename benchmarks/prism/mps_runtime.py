"""Isolated MPS lifetime for the MuxServe port on the existing experiment host.

MPS enables concurrent model processes. The pinned SGLang backend still uses one
process for both prefill and decode; this is not MuxServe's dual-context SM split.
Never start outside the experiment's exclusive GPU lock.
"""
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def live_controllers(proc=Path('/proc')):
    """Container PID 1 may retain exited MPS children until container teardown."""
    live=[]
    for p in Path(proc).glob('[0-9]*/comm'):
        try:
            if not p.read_text().strip().startswith('nvidia-cuda-mps'):
                continue
            states=[line.split()[1] for line in (p.parent/'status').read_text().splitlines()
                    if line.startswith('State:')]
            if states != ['Z']:
                live.append(str(p.parent))
        except FileNotFoundError:
            pass  # Process exited between directory scan and read.
    return live


def verify_clients(out,env):
    full={**os.environ,**env};binary=shutil.which('nvidia-cuda-mps-control')
    query=subprocess.run([binary],input='get_server_list\n',text=True,capture_output=True,env=full,timeout=30)
    clients={}
    for pid in query.stdout.split():
        if pid.isdigit():
            c=subprocess.run([binary],input=f'get_client_list {pid}\n',text=True,capture_output=True,env=full,timeout=30)
            clients[pid]=[p for p in c.stdout.split() if p.isdigit()]
    record={'server_list':query.stdout,'client_pids':clients,'verified':any(clients.values())}
    (Path(out)/'mps-live-clients.json').write_text(json.dumps(record,indent=2)+'\n')
    if not record['verified']:raise RuntimeError('MPS has no confirmed CUDA clients after engine warmup')


@contextlib.contextmanager
def mps(out):
    binary=shutil.which('nvidia-cuda-mps-control')
    if not binary:raise RuntimeError('MPS control binary unavailable')
    # Refuse to manage an unrelated controller. Dedicated experimental host only.
    other=live_controllers()
    if other:raise RuntimeError(f'Existing MPS daemon: {other}')
    out=Path(out);pipe=Path('/tmp')/f'prism-mps-{os.getpid()}'
    pipe.mkdir(exist_ok=False);logs=out/'mps-logs';logs.mkdir(exist_ok=False)
    env={'CUDA_MPS_PIPE_DIRECTORY':str(pipe),'CUDA_MPS_LOG_DIRECTORY':str(logs.resolve()),
         'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE':'100'}
    full={**os.environ,**env}
    subprocess.run([binary,'-d'],env=full,check=True,timeout=30)
    try:
        yield env
    finally:
        query=subprocess.run([binary],input='get_server_list\n',text=True,capture_output=True,env=full,timeout=30)
        clients={}
        for pid in query.stdout.split():
            if pid.isdigit():
                c=subprocess.run([binary],input=f'get_client_list {pid}\n',text=True,capture_output=True,env=full,timeout=30)
                clients[pid]=c.stdout
        (out/'mps.json').write_text(json.dumps({'enabled':True,'server_list':query.stdout,
             'stderr':query.stderr,'clients_at_teardown':clients,'thread_percentage':100,
             'limitation':'Shared model processes, not distinct prefill/decode contexts'},indent=2)+'\n')
        stopped=subprocess.run([binary],input='quit\n',text=True,capture_output=True,env=full,timeout=30)
        if stopped.returncode:raise RuntimeError(f'MPS shutdown failed: {stopped.stderr}')
        shutil.rmtree(pipe)
