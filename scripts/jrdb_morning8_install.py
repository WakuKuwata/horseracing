"""Install only the owned 08:00 race-card and quote capture LaunchAgent."""
import json
import os
from pathlib import Path
import plistlib
import subprocess
from scripts.jrdb_morning184 import common as C

LABEL='jp.horseracing.jrdb-morning8'

def install():
    root=C.ROOT; log=root/'artifacts/source-exclusive180/morning8/launchd';log.mkdir(parents=True,exist_ok=True,mode=0o700)
    agents=Path.home()/'Library/LaunchAgents';agents.mkdir(parents=True,exist_ok=True,mode=0o700)
    target=agents/(LABEL+'.plist');C.require(not target.is_symlink(),'MORNING8_PLIST_UNSAFE')
    moments=[(7,20),(7,25),(7,35),(7,50),(8,0),(8,10)]
    value={'Label':LABEL,'ProgramArguments':[str(root/'live/.venv/bin/python'),'-m','scripts.jrdb_morning8_dayview','--send'],
           'WorkingDirectory':str(root),'EnvironmentVariables':{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'},
           'StartCalendarInterval':[{'Hour':h,'Minute':m} for h,m in moments],
           'StandardOutPath':str(log/'stdout.log'),'StandardErrorPath':str(log/'stderr.log'),'Umask':63}
    expected=plistlib.dumps(value);created=False
    if target.exists():C.require(target.read_bytes()==expected,'MORNING8_EXISTING_PLIST_DIFFERS')
    else:
        with target.open('xb') as f:f.write(expected);f.flush();os.fsync(f.fileno())
        os.chmod(target,0o600);created=True
    domain=f'gui/{os.getuid()}'
    if subprocess.run(['/bin/launchctl','print',f'{domain}/{LABEL}'],capture_output=True).returncode:
        result=subprocess.run(['/bin/launchctl','bootstrap',domain,str(target)],capture_output=True)
        if result.returncode:
            if created:target.unlink()
            raise RuntimeError('MORNING8_LAUNCHCTL_BOOTSTRAP_FAILED')
    return {'status':'INSTALLED','label':LABEL,'plist':str(target),'schedule_jst':[f'{h:02}:{m:02}' for h,m in moments]}

if __name__=='__main__':print(json.dumps(install(),ensure_ascii=False))
