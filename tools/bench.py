"""Mediciones de rendimiento: corre una versión para varios N y varios P, repite y resume.

Uso:
    python tools/bench.py --version mp --procs 1 2 4 8
    python tools/bench.py --version mp --extra "--strategy local" --n 20000 50000 --reps 5
    python tools/bench.py --version mpi --procs 1 2 4 8 16 --tipo dos_cumulos
    python tools/bench.py --cmd "./c_omp/bh" --label omp --procs 1 2 4

Pasos:
  1. Para cada N genera la distribución en data/bench/ (si ya existe, la reutiliza).
  2. Para cada N, cada P y cada repetición corre la versión con el CLI común y --timing.
     La versión mide sin el paso de calentamiento (compilación de Numba); bench.py no mide nada por
     su cuenta: lee el CSV version,N,P,fase,segundos que escribe la versión.
  3. Escribe todas las filas en results/bench_<etiqueta>_<tipo>.csv, con la columna rep y una fase
     "total" (suma de las fases), y muestra una tabla con la mediana del total, el speedup y la eficiencia.

Speedup S(P) = T(1) / T(P) y eficiencia E(P) = S(P) / P, con T = mediana del total de las repeticiones.
Se usa la mediana y no el promedio porque una repetición lenta (otro programa usando la CPU) no la mueve.
"""
import argparse
import csv
import os
import shlex
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tools.gen_dist import DISTRIBUCIONES, generate, save        # noqa: E402
from tools.verify import VERSION_COMMANDS                          # noqa: E402

# PUNTO DE MODIFICACIÓN: valores por defecto de las mediciones.
DEFAULT_N = [20000, 50000, 100000, 200000]
DEFAULT_PROCS = [1, 2, 4, 8]
DEFAULT_STEPS = 10      # pocos pasos bastan: cada paso cuesta lo mismo y el calentamiento no se mide
DEFAULT_REPS = 3


def parse_args():
    parser = argparse.ArgumentParser(description="Mediciones de tiempo por fase, speedup y eficiencia")
    parser.add_argument("--version", choices=sorted(VERSION_COMMANDS), help="versión a medir")
    parser.add_argument("--cmd", help="comando propio en lugar de la tabla (sin el CLI común)")
    parser.add_argument("--extra", default="", help='argumentos extra para la versión, p. ej. "--strategy local"')
    parser.add_argument("--label", help="etiqueta del archivo de salida (por defecto: la versión)")
    parser.add_argument("--tipo", choices=sorted(DISTRIBUCIONES), default="plummer")
    parser.add_argument("--n", type=int, nargs="+", default=DEFAULT_N)
    parser.add_argument("--procs", type=int, nargs="+", default=DEFAULT_PROCS)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--dt", type=float, default=1e-3)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", help="CSV de salida (por defecto results/bench_<etiqueta>_<tipo>.csv)")
    args = parser.parse_args()
    if not args.version and not args.cmd:
        parser.error("hay que dar --version o --cmd")
    if args.reps < 1:
        parser.error("--reps debe ser al menos 1")
    return args


def prepare_input(tipo, n, seed):
    """Ruta de la distribución en data/bench/; la genera solo si no existe (generar 200k tarda)."""
    folder = os.path.join(REPO, "data", "bench")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{tipo}_{n}_{seed}.txt")
    if not os.path.exists(path):
        pos, vel, mass = generate(tipo, n, seed)
        save(path, pos, vel, mass)
    return path


def build_command(args, input_path, n_procs, timing_path):
    """Comando de la versión (tabla o --cmd) + --extra + el CLI común con --timing."""
    if args.cmd:
        base = shlex.split(args.cmd)
    else:
        base = [part.replace("{P}", str(n_procs)) for part in VERSION_COMMANDS[args.version]]
    common = [
        "--input", input_path,
        "--steps", str(args.steps),
        "--dt", str(args.dt),
        "--theta", str(args.theta),
        "--eps", str(args.eps),
        "--workers", str(n_procs),
        "--timing", timing_path,
    ]
    return base + shlex.split(args.extra) + common


def read_timing(path):
    """Lee el CSV version,N,P,fase,segundos de la versión -> (version, {fase: segundos})."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{path} no tiene filas")
    return rows[0]["version"], {row["fase"]: float(row["segundos"]) for row in rows}


def run_once(args, input_path, n_procs):
    """Una corrida: devuelve (version, {fase: segundos}) o lanza un error si la versión falla."""
    with tempfile.TemporaryDirectory() as tmp:
        timing_path = os.path.join(tmp, "timing.csv")
        command = build_command(args, input_path, n_procs, timing_path)
        result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout + result.stderr, file=sys.stderr)
            raise RuntimeError(f"la versión terminó con código {result.returncode}: {shlex.join(command)}")
        return read_timing(timing_path)


def print_summary(rows):
    """Tabla por N y P: mediana del total, speedup contra P = 1 (o el menor P medido) y eficiencia."""
    totals = {}
    for row in rows:
        if row["fase"] == "total":
            totals.setdefault((row["N"], row["P"]), []).append(row["segundos"])
    print(f"\n{'N':>8} {'P':>4} {'total (s)':>10} {'min':>8} {'max':>8} {'speedup':>8} {'eficiencia':>10}")
    for n in sorted({key[0] for key in totals}):
        procs = sorted(p for (nn, p) in totals if nn == n)
        base_p = procs[0]
        t_base = float(np.median(totals[(n, base_p)])) * base_p    # si no hay P = 1, se estima T(1) = P·T(P)
        for p in procs:
            values = totals[(n, p)]
            t = float(np.median(values))
            speedup = t_base / t
            print(f"{n:>8} {p:>4} {t:>10.3f} {min(values):>8.3f} {max(values):>8.3f} "
                  f"{speedup:>8.2f} {speedup / p:>10.2f}")
        if base_p != 1:
            print(f"         (sin P = 1: speedup estimado con T(1) = {base_p}·T({base_p}))")


def main():
    args = parse_args()
    label = args.label or args.version or "cmd"
    output = args.output or os.path.join(REPO, "results", f"bench_{label}_{args.tipo}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    rows = []
    for n in args.n:
        input_path = prepare_input(args.tipo, n, args.seed)
        for n_procs in args.procs:
            for rep in range(args.reps):
                version, times = run_once(args, input_path, n_procs)
                times["total"] = sum(times.values())
                for phase, seconds in times.items():
                    rows.append({"version": version, "tipo": args.tipo, "N": n, "P": n_procs,
                                 "rep": rep, "fase": phase, "segundos": seconds})
                print(f"{version} {args.tipo} N = {n} P = {n_procs} rep {rep}: total {times['total']:.3f} s",
                      flush=True)
            # Se escribe después de cada P: si una corrida larga falla, lo medido no se pierde.
            write_rows(output, rows)

    print_summary(rows)
    print(f"\nFilas guardadas en {output}")


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["version", "tipo", "N", "P", "rep", "fase", "segundos"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "segundos": f"{row['segundos']:.6f}"})


if __name__ == "__main__":
    main()
