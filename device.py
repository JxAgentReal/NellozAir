"""Machine-local InstantConnect settings. No pairing material is stored here."""
from pathlib import Path
import argparse,json,re

ROOT=Path(__file__).resolve().parent
FILE=ROOT/'local/device.json'

def validate(cfg):
    for k in ('distro','user','usb','name'):
        if not isinstance(cfg.get(k),str) or not cfg[k].strip() or cfg[k].startswith('-') or any(ord(c)<32 for c in cfg[k]):
            raise ValueError(f'Supply a valid {k}')
    if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{4}',cfg['usb'],re.I):raise ValueError('Expected USB VID:PID')
    if not re.fullmatch(r'[a-z_][a-z0-9_.-]*',cfg['user'],re.I) or cfg['user']=='root':
        raise ValueError('Select the non-root WSL user with the existing band identity')
    return cfg

def configuration():
    if not FILE.is_file():raise SystemExit("Run python device.py --help and configure your own device first.")
    return validate(json.loads(FILE.read_bytes()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('distro','user','usb','name'):p.add_argument('--'+key,required=True)
    data=validate(vars(p.parse_args()))
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print("Saved local device settings. Pairing was not changed.")

