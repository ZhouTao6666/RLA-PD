import subprocess,sys,shlex
for p in (0,2,3,4,5,6):
 args=['--p',str(p),*sys.argv[1:]]
 subprocess.run([sys.executable,'-m','experiments.pilot.bench','--dry-run',*args],check=True)
 print(shlex.join(['sbatch','experiments/pilot/bench.slurm',*args]),flush=True)
