"""Verified, resumable SSH publication; never overwrites a different archive."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def files(root):
    root = Path(root)
    result = []
    for p in sorted(root.rglob('*')):
        if p.is_symlink():
            raise ValueError('备份载荷中包含符号链接，保留原数据：' + str(p))
        if p.is_file():
            result.append(dict(path=p.relative_to(root).as_posix(), size=p.stat().st_size, sha256=sha(p)))
    return result


def ssh(settings):
    for key in ('host', 'user'):
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', settings[key]):
            raise ValueError('SSH 主机或用户名无效')
    port = settings['port']
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('SSH 端口无效')
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', '-p', str(port),
            '-l', settings['user']]


REMOTE = r'''
import json,sys,hashlib,os,fcntl
from pathlib import Path
r=json.load(sys.stdin)
if r['operation']=='check':
 import shutil
 print(json.dumps(dict(status='PASS',rsync=bool(shutil.which('rsync')))));sys.exit()
dest=Path(r['destination'])
if not dest.is_absolute() or '..' in dest.parts or dest==Path('/'):
 raise ValueError('Invalid destination')
def safe(p):
 for v in (p,*p.parents):
  if v.is_symlink():raise ValueError('Symlink in remote path')
safe(dest)
def verify(root):
 expected={x['path'] for x in r['files']}
 actual=set()
 for p in root.rglob('*'):
  if p.is_symlink():raise ValueError('Symlink in archive')
  if p.is_file():actual.add(p.relative_to(root).as_posix())
 if actual!=expected:raise ValueError('Remote file list differs; no overwrite')
 for x in r['files']:
  p=root/x['path'];safe(p)
  if not p.is_relative_to(root) or '..' in Path(x['path']).parts:raise ValueError('Unsafe file name')
  if p.stat().st_size!=x['size']:raise ValueError('Remote size mismatch: '+x['path'])
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
  if h.hexdigest()!=x['sha256']:raise ValueError('Remote SHA256 mismatch: '+x['path'])
token=hashlib.sha256(json.dumps([str(dest),r['files']],sort_keys=True).encode()).hexdigest()
stage=dest.parent/'.storage-upload'/token
lock=dest.parent/'.storage-upload'/('lock-'+hashlib.sha256(str(dest).encode()).hexdigest())
safe(stage);safe(lock);lock.parent.mkdir(parents=True,exist_ok=True)
with lock.open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 if dest.exists():
  verify(dest);result=dict(status='verified',destination=str(dest))
 elif r['operation']=='prepare':
  stage.mkdir(parents=True,exist_ok=True);result=dict(status='staging',stage=str(stage))
 elif r['operation']=='commit':
  verify(stage)
  for p in stage.rglob('*'):
   if p.is_file():
    with p.open('rb') as x:os.fsync(x.fileno())
  for p in sorted([stage,*[v for v in stage.rglob('*') if v.is_dir()]],key=lambda v:len(v.parts),reverse=True):
   fd=os.open(p,os.O_RDONLY);os.fsync(fd);os.close(fd)
  stage.rename(dest)
  fd=os.open(dest.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
  verify(dest);result=dict(status='verified',destination=str(dest))
 else:raise ValueError('Remote archive missing')
print(json.dumps(result))
'''


def call(settings, request):
    result = subprocess.run([*ssh(settings), settings['host'], shlex.join(['python3', '-c', REMOTE])],
                            input=json.dumps(request), capture_output=True, text=True, timeout=3600)
    if result.returncode:
        raise RuntimeError(result.stderr.strip()[-1500:] or '远端核验失败')
    return json.loads(result.stdout)


def transfer(settings, source, destination, manifest):
    source = Path(source)
    request = dict(destination=str(destination), files=manifest)
    result = call(settings, dict(request, operation='prepare'))
    if result['status'] != 'verified':
        subprocess.run(['rsync', '-rlt', '--checksum', '--partial', '--protect-args', '--from0',
                        '--files-from=-', '-e', shlex.join(ssh(settings)), str(source) + '/',
                        settings['host'] + ':' + result['stage'] + '/'],
                       input=b''.join(x['path'].encode() + b'\0' for x in manifest),
                       capture_output=True, check=True, timeout=3600)
        result = call(settings, dict(request, operation='commit'))
    # A separate readback is required before local release.
    return call(settings, dict(request, operation='verify'))
