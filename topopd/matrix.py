import subprocess,sys,shlex
for p in (0,2,3,4,5,6):
 args=['--p',str(p),*sys.argv[1:]]
 subprocess.run([sys.executable,'bench.py','--dry-run',*args],check=True)
 print(shlex.join(['sbatch','bench.slurm',*args]),flush=True)
