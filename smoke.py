"""One neutral protocol frame, no BLE, OS input or access to personal recordings."""
from pathlib import Path
import struct,subprocess,sys,math
root=Path(__file__).resolve().parent
worker=root/'personal-13/focus260/worker260.py'
python=Path(sys.argv[1]) if len(sys.argv)>1 else root/'personal-13/.venv/Scripts/python.exe'
packet=struct.pack('<Qd',1,1.)+struct.pack('<H',32768)*3072*8
run=subprocess.run([str(python),'-B','-u',str(worker)],input=packet,stdout=subprocess.PIPE,timeout=120,check=True)
ready,row=run.stdout.decode().splitlines()
values=row.split()
if ready!='ready' or len(values)!=9 or not all(math.isfinite(float(x)) for x in values[2:]):
    raise SystemExit("Incorrect worker response")
print("Nelloz 260 loaded and returned a valid frame. This checks the protocol only.")

