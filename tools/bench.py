"""Mediciones de rendimiento: corre una versión para varios N y varios P, repite y resume.

Uso:
    python tools/bench.py --version mp --procs 1 2 4 8
    python tools/bench.py --version mp --extra "--strategy local" --n 20000 50000 --reps 5
    python tools/bench.py --version mpi --procs 1 2 4 8 16 --tipo dos_cumulos
    python tools/bench.py --cmd "./c_omp/bh" --label omp --procs 1 2 4
    python tools/bench.py --version mp --variant "--strategy shared" --variant "--strategy local" --label mp

Pasos:
  1. Para cada N genera la distribución en data/bench/ (si ya existe, la reutiliza).
  2. Para cada N, cada P y cada repetición corre la versión con el CLI común y --timing; si hay varias
     --variant, las corre una tras otra dentro de la misma repetición (alternadas), para que el ruido de la
     máquina (temperatura, frecuencia turbo, otros programas) afecte a todas por igual. Medir primero todo
     shared y después todo local dio diferencias de hasta 18 % en la misma configuración.
     La versión mide sin el paso de calentamiento (compilación de Numba); bench.py no mide nada por
     su cuenta: lee el CSV version,N,P,fase,segundos que escribe la versión.
  3. Escribe todas las filas en results/bench_<etiqueta>_<tipo>.csv, con las columnas variante y rep y una
     fase "total" (suma de las fases), y muestra por variante la mediana del total, el speedup y la
     eficiencia; con varias variantes, también el tiempo de cada una relativo a la primera.

Speedup S(P) = T(1) / T(P) y eficiencia E(P) = S(P) / P, con T = mediana del total de las repeticiones.
Se usa la mediana y no el promedio porque una repetición lenta (otro programa usando la CPU) no la mueve.

Ojo con "total" en MPI: cada fase del CSV es la del proceso más lento EN ESA FASE (Reduce con MAX), y
el más lento puede ser un proceso distinto en cada fase. La suma de máximos es mayor o igual que el
máximo de las sumas, así que "total" sobrestima un poco el tiempo real de la corrida en MPI. En mp,
omp y cuda las fases se miden en un solo lugar y "total" es exacto.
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
    parser.add_argument("--extra", default="", help='argumentos extra para todas las corridas')
    parser.add_argument("--variant", action="append",
                        help='variante a comparar (se puede repetir), p. ej. --variant "--strategy local"')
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
    if not args.variant:
        args.variant = [""]             # una sola variante: solo el CLI común (y --extra)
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


def build_command(args, variant, input_path, n_procs, timing_path):
    """Comando de la versión (tabla o --cmd) + --extra + la variante + el CLI común con --timing."""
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
    return base + shlex.split(args.extra) + shlex.split(variant) + common


def read_timing(path):
    """Lee el CSV version,N,P,fase,segundos de la versión -> (version, {fase: segundos})."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{path} no tiene filas")
    return rows[0]["version"], {row["fase"]: float(row["segundos"]) for row in rows}


def run_once(args, variant, input_path, n_procs):
    """Una corrida: devuelve (version, {fase: segundos}) o lanza un error si la versión falla."""
    with tempfile.TemporaryDirectory() as tmp:
        timing_path = os.path.join(tmp, "timing.csv")
        command = build_command(args, variant, input_path, n_procs, timing_path)
        result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout + result.stderr, file=sys.stderr)
            raise RuntimeError(f"la versión terminó con código {result.returncode}: {shlex.join(command)}")
        return read_timing(timing_path)


def print_summary(rows, variants):
    """Tabla por variante, N y P: mediana del total, speedup contra P = 1 (o el menor P medido) y
    eficiencia. Con varias variantes, la columna "vs 1ª" es la mediana de esta variante dividida por la
    de la primera variante con el mismo N y P (menos de 1 = más rápida que la primera)."""
    totals = {}
    for row in rows:
        if row["fase"] == "total":
            totals.setdefault((row["variante"], row["N"], row["P"]), []).append(row["segundos"])
    median = {key: float(np.median(values)) for key, values in totals.items()}
    print(f"\n{'variante':>22} {'N':>8} {'P':>4} {'total (s)':>10} {'min':>8} {'max':>8} "
          f"{'speedup':>8} {'eficiencia':>10} {'vs 1ª':>6}")
    for variant in variants:
        for n in sorted({key[1] for key in totals if key[0] == variant}):
            procs = sorted(key[2] for key in totals if key[0] == variant and key[1] == n)
            base_p = procs[0]
            t_base = median[(variant, n, base_p)] * base_p        # sin P = 1 se estima T(1) = P·T(P)
            for p in procs:
                values = totals[(variant, n, p)]
                t = median[(variant, n, p)]
                speedup = t_base / t
                ratio = t / median[(variants[0], n, p)] if (variants[0], n, p) in median else float("nan")
                print(f"{variant or '-':>22} {n:>8} {p:>4} {t:>10.3f} {min(values):>8.3f} {max(values):>8.3f} "
                      f"{speedup:>8.2f} {speedup / p:>10.2f} {ratio:>6.3f}")
            if base_p != 1:
                print(f"{'':>22} (sin P = 1: speedup estimado con T(1) = {base_p}·T({base_p}))")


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
                for variant in args.variant:          # alternadas dentro de cada repetición
                    version, times = run_once(args, variant, input_path, n_procs)
                    times["total"] = sum(times.values())
                    for phase, seconds in times.items():
                        rows.append({"version": version, "variante": variant, "tipo": args.tipo, "N": n,
                                     "P": n_procs, "rep": rep, "fase": phase, "segundos": seconds})
                    print(f"{version} [{variant or '-'}] {args.tipo} N = {n} P = {n_procs} rep {rep}: "
                          f"total {times['total']:.3f} s", flush=True)
            # Se escribe después de cada P: si una corrida larga falla, lo medido no se pierde.
            write_rows(output, rows)

    print_summary(rows, args.variant)
    print(f"\nFilas guardadas en {output}")


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["version", "variante", "tipo", "N", "P", "rep", "fase", "segundos"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "segundos": f"{row['segundos']:.6f}"})


if __name__ == "__main__":
    main()
