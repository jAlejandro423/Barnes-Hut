"""Demo en vivo: corre las versiones sobre una distribución, resume tiempos y comprueba fuerzas con N completo.

Uso (con htop o el Administrador de tareas abierto al lado):
    python tools/demo.py --input distribucion_del_profe.txt
    python tools/demo.py --input d.txt --versions mp omp --workers 8 --steps 5
    python tools/demo.py --input d.txt --versions mp --extra mp="--strategy local"
    python tools/demo.py --input d.txt --versions mpi --extra mpi="--partition orb"

Pasos:
  1. Corre cada versión con el CLI común, --timing y --dump-forces. Su salida se ve en vivo (cada versión
     imprime su propio desbalance e interacciones), para comentarla mientras corre.
  2. Si una versión falla o no está compilada, lo dice y sigue con las demás.
  3. Al final: tabla de segundos por fase y total de cada versión.
  4. Fuerzas del paso 0 contra la suma directa en una MUESTRA de partículas (--muestra, 500 por defecto),
     cada una contra las N: cuesta M·N en lugar de N², así se comprueba la versión con el N completo de la
     distribución de la demo. Mismos límites que verify.py (mediana y percentil 99, según θ).
     La energía no se comprueba: con N grande U es O(N²) (para eso está verify.py con N pequeño).
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tools.direct_sum import direct_accelerations_sample     # noqa: E402
from tools.verify import VERSION_COMMANDS, force_tolerances    # noqa: E402

PHASES = ["ordenamiento", "arbol", "recorrido", "integracion", "comunicacion"]
BINARIES = {"omp": "c_omp/bh", "cuda": "cuda/bh"}   # las versiones compiladas: hay que hacer make antes


def parse_args():
    parser = argparse.ArgumentParser(description="Demo: corre las versiones, resume tiempos y comprueba fuerzas")
    parser.add_argument("--input", required=True, help="distribución (N filas x 7 columnas)")
    parser.add_argument("--versions", nargs="+", choices=sorted(VERSION_COMMANDS), default=["mp", "mpi", "omp"],
                        help="versiones a correr (cuda solo donde haya GPU y cuda/bh compilado)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dt", type=float, default=1e-3)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--extra", action="append", default=[],
                        help='argumentos propios de una versión, p. ej. --extra mpi="--partition orb"')
    parser.add_argument("--muestra", type=int, default=500, help="partículas para comprobar fuerzas (0 = no)")
    parser.add_argument("--seed", type=int, default=0, help="semilla de la muestra")
    return parser.parse_args()


def extra_args(args, version):
    """Lo que se haya dado con --extra version="..." para esta versión."""
    result = []
    for item in args.extra:
        name, _, value = item.partition("=")
        if name == version:
            result += shlex.split(value)
    return result


def run_version(args, version, input_path, out_folder):
    """Corre una versión con la salida en vivo. Devuelve (tiempos por fase, ruta de fuerzas) o None si falla."""
    if version in BINARIES and not os.path.exists(os.path.join(REPO, BINARIES[version])):
        print(f"  {version}: no existe {BINARIES[version]} (falta compilar: make -C {os.path.dirname(BINARIES[version])})")
        return None
    timing_path = os.path.join(out_folder, f"tiempos_{version}.csv")
    forces_path = os.path.join(out_folder, f"fuerzas_{version}.txt")
    for path in (timing_path, forces_path):            # que no se lea un resultado de otra corrida
        if os.path.exists(path):
            os.remove(path)
    base = [part.replace("{P}", str(args.workers)) for part in VERSION_COMMANDS[version]]
    command = base + extra_args(args, version) + [
        "--input", input_path, "--steps", str(args.steps), "--dt", str(args.dt),
        "--theta", str(args.theta), "--eps", str(args.eps), "--workers", str(args.workers),
        "--timing", timing_path, "--dump-forces", forces_path,
    ]
    print(f"\n========== {version} ==========")
    print("$ " + shlex.join(command), flush=True)
    start = time.perf_counter()
    result = subprocess.run(command, cwd=REPO)          # sin capturar: la salida se ve en vivo
    wall = time.perf_counter() - start
    if result.returncode != 0 or not os.path.exists(timing_path):
        print(f"  {version}: FALLÓ (código {result.returncode})")
        return None
    times = {}
    with open(timing_path) as f:
        next(f)                                         # encabezado version,N,P,fase,segundos
        for line in f:
            fields = line.strip().split(",")
            times[fields[3]] = float(fields[4])
    times["total"] = sum(times.values())
    times["proceso"] = wall                             # con arranque y compilación: lo que se esperó
    return times, forces_path


def print_times(results):
    """Tabla de segundos por fase (suma de los pasos medidos) y total, una fila por versión."""
    columns = PHASES + ["total", "proceso"]
    print("\n" + f"{'versión':>8} " + " ".join(f"{c[:12]:>12}" for c in columns))
    for version, (times, _) in results.items():
        cells = [f"{times[c]:12.3f}" if c in times else f"{'-':>12}" for c in columns]
        print(f"{version:>8} " + " ".join(cells))
    print("(segundos; 'total' = suma de las fases medidas, 'proceso' = incluye arranque y compilación)")


def check_sample(results, pos, mass, args):
    """Fuerzas del paso 0 de cada versión contra la suma directa en una muestra de partículas."""
    n = pos.shape[0]
    m = min(args.muestra, n)
    targets = np.sort(np.random.default_rng(args.seed).choice(n, size=m, replace=False)).astype(np.int64)
    start = time.perf_counter()
    acc_ref = direct_accelerations_sample(pos, mass, args.eps, targets)
    print(f"\nFuerzas del paso 0 contra la suma directa: {m} partículas al azar contra las {n} "
          f"({time.perf_counter() - start:.1f} s)")
    median_tol, p99_tol = force_tolerances(args.theta)
    print(f"{'versión':>8} {'mediana':>10} {'p99':>10} {'máximo':>10}   (límites: mediana {median_tol:.1e}, "
          f"p99 {p99_tol:.1e})")
    for version, (_, forces_path) in results.items():
        if not os.path.exists(forces_path):
            print(f"{version:>8}  no escribió {forces_path}")
            continue
        acc = np.loadtxt(forces_path, ndmin=2)
        if acc.shape != (n, 3) or not np.all(np.isfinite(acc[targets])):
            print(f"{version:>8}  FALLA: forma {acc.shape} o valores NaN/infinitos")
            continue
        error = np.linalg.norm(acc[targets] - acc_ref, axis=1) / np.linalg.norm(acc_ref, axis=1)
        median, p99 = np.median(error), np.percentile(error, 99)
        verdict = "ok" if median < median_tol and p99 < p99_tol else "FALLA"
        print(f"{version:>8} {median:10.2e} {p99:10.2e} {error.max():10.2e}   {verdict}")


def main():
    args = parse_args()
    input_path = os.path.abspath(args.input)           # las versiones corren con cwd = REPO
    data = np.loadtxt(input_path, ndmin=2)
    pos = np.ascontiguousarray(data[:, 0:3])
    mass = np.ascontiguousarray(data[:, 6])
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    print(f"N = {pos.shape[0]}, masa total = {mass.sum():.6g}, caja: min = {np.round(lo, 4)}, max = {np.round(hi, 4)}")
    print(f"P = {args.workers}, pasos = {args.steps}, dt = {args.dt}, theta = {args.theta}, eps = {args.eps}")

    out_folder = os.path.join(REPO, "data", "demo")
    os.makedirs(out_folder, exist_ok=True)
    results = {}
    for version in args.versions:
        outcome = run_version(args, version, input_path, out_folder)
        if outcome is not None:
            results[version] = outcome

    if not results:
        print("\nNinguna versión terminó.")
        sys.exit(1)
    print_times(results)
    if args.muestra > 0:
        check_sample(results, pos, mass, args)


if __name__ == "__main__":
    main()
