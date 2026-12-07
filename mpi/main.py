"""Barnes-Hut con MPI (mpi4py): reparto por costo sobre la curva de Morton y LET con Alltoallv.

Cada proceso tiene solo sus partículas y su árbol; de los demás recibe solo las ramas que necesita (LET).
Un paso: reparto (partition.py) -> orden y árbol local -> LET (let.py) -> recorrido -> kick/drift local.
Todas las llamadas MPI son colectivas y todos los procesos las hacen en el mismo orden, también los vacíos.

Uso:
    mpirun -n 4 python mpi/main.py --input data/u20k.txt --steps 100 --timing tiempos.csv
    (P lo da mpirun -n; --workers se ignora. Sin mpirun corre con P = 1.)
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np

# Raíz del repo calculada desde este archivo: funciona desde cualquier carpeta.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from mpi4py import MPI                                                                  # noqa: E402

from core_py.integrate import drift, kick, kinetic_energy, potential_energy             # noqa: E402
from core_py.morton import morton_codes, morton_order                                   # noqa: E402
from core_py.traverse import compute_accelerations                                     # noqa: E402
from core_py.tree import build_tree, compute_mass_com                                   # noqa: E402
from mpi.let import exchange_lets                                                       # noqa: E402
from mpi.partition import (destinations, gather_codes_and_costs,                       # noqa: E402
                           gather_positions_and_costs, global_cube, migrate,
                           orb_destinations, splitters_from_costs)


def parse_args():
    """CLI común a todas las versiones (ver CLAUDE.md raíz). Valores por defecto del contrato."""
    parser = argparse.ArgumentParser(description="Barnes-Hut, versión MPI.")
    parser.add_argument("--input", required=True, help="archivo de 7 columnas: x y z vx vy vz m")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dt", type=float, default=1e-3)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=1, help="se ignora: P lo da mpirun -n")
    parser.add_argument("--partition", choices=["morton", "orb"], default="morton",
                        help="morton: cortes de la curva por costo; orb: bisección recursiva por costo")
    parser.add_argument("--dump-forces", help="aceleraciones del paso 0, N×3, en el orden de entrada")
    parser.add_argument("--energy-log", help="CSV step,K,U,E (U es O(N²): solo para N pequeño)")
    parser.add_argument("--timing", help="CSV version,N,P,fase,segundos")
    return parser.parse_args()


def read_input(path):
    """Lee el archivo de partículas. -> (pos float64[N,3], vel float64[N,3], mass float64[N]).

    ascontiguousarray: las columnas de un arreglo 2D no son contiguas, y Numba es más rápido con
    arreglos contiguos.
    """
    data = np.loadtxt(path, ndmin=2)
    pos = np.ascontiguousarray(data[:, 0:3])
    vel = np.ascontiguousarray(data[:, 3:6])
    mass = np.ascontiguousarray(data[:, 6])
    return pos, vel, mass


PHASES = ["ordenamiento", "arbol", "recorrido", "integracion", "comunicacion"]

MAX_N_ENERGY = 5000     # PUNTO DE MODIFICACIÓN: tope de N para --energy-log (U es O(N²)). Mismo valor
                        # que BH_MAX_N_ENERGY en core_c/common.h y que el --n 5000 de verify.py.


def add_time(times, phase, start):
    """Suma a times[phase] los segundos desde start. Devuelve el instante actual (inicio de la siguiente fase)."""
    now = time.perf_counter()
    times[phase] += now - start
    return now


def redistribute(pos, vel, mass, ids, cost, partition, comm, times):
    """Reparte las partículas entre los procesos según el costo. Cada proceso llama con las suyas.

    partition: "morton" o "orb" (--partition).
    -> (pos, vel, mass, ids, cost, origin, size): las partículas que ahora son de este proceso y el cubo
    global (el mismo en todos los procesos).
    Todos los procesos llaman a las mismas colectivas en el mismo orden, también los que no tienen
    partículas. El if de partition no rompe eso: partition viene de la línea de comandos y es igual en
    todos los procesos, así que todos entran a la misma rama.
    """
    t = time.perf_counter()
    origin, size = global_cube(pos, comm)                       # Allreduce MIN/MAX
    t = add_time(times, "comunicacion", t)
    # PUNTO DE MODIFICACIÓN: estrategia de particionado. Cada rama calcula dest = proceso de cada
    # partícula local; la migración de abajo es la misma para las dos.
    if partition == "morton":           # cortes de la curva de Morton por costo acumulado
        codes = morton_codes(pos, origin, size)
        t = add_time(times, "ordenamiento", t)
        all_codes, all_cost = gather_codes_and_costs(codes, cost, comm)          # Allgatherv
        t = add_time(times, "comunicacion", t)
        splitters = splitters_from_costs(all_codes, all_cost, comm.Get_size())
        dest = destinations(codes, splitters)
    else:                               # "orb": bisección recursiva del espacio por costo
        all_pos, all_cost, offset = gather_positions_and_costs(pos, cost, comm)   # Allgatherv
        t = add_time(times, "comunicacion", t)
        all_dest = orb_destinations(all_pos, all_cost, comm.Get_size())
        dest = all_dest[offset:offset + pos.shape[0]]                           # el tramo de mis partículas
    t = add_time(times, "ordenamiento", t)
    pos, vel, mass, ids, cost = migrate(pos, vel, mass, ids, cost, dest, comm)   # Alltoall + Alltoallv
    add_time(times, "comunicacion", t)
    return pos, vel, mass, ids, cost, origin, size


def sort_local(pos, vel, mass, ids, cost, origin, size):
    """Ordena por Morton las partículas de este proceso (con el cubo GLOBAL). -> mismos arreglos + codes.

    Se reordenan TODOS los arreglos de partícula con la misma permutación: si vel quedara en el orden
    viejo, el kick siguiente mezclaría velocidades de partículas distintas.
    ids[i] = índice de la partícula i en el archivo de entrada (para --dump-forces).
    """
    codes = morton_codes(pos, origin, size)
    perm = morton_order(codes)
    return pos[perm], vel[perm], mass[perm], ids[perm], cost[perm], codes[perm]


def forces(pos, vel, mass, ids, cost, partition, theta, eps, comm, times):
    """Un cálculo de fuerzas con P procesos: reparto, árbol local, LET y recorrido.

    cost: interacciones de cada partícula en el paso anterior (1 en el paso 0); decide el reparto.
    partition: "morton" o "orb" (--partition).
    -> (pos, vel, mass, ids, acc, cost): las partículas de este proceso (pueden ser otras que al entrar),
    en orden de Morton, con su aceleración y su costo nuevo (float64, viaja en la próxima migración).
    times: diccionario fase -> segundos acumulados de ESTE proceso.
    """
    pos, vel, mass, ids, cost, origin, size = redistribute(pos, vel, mass, ids, cost, partition, comm, times)
    t = time.perf_counter()
    pos, vel, mass, ids, cost, codes = sort_local(pos, vel, mass, ids, cost, origin, size)
    t = add_time(times, "ordenamiento", t)
    tree = build_tree(codes, origin, size)              # cubo global: celdas alineadas en todos
    compute_mass_com(tree, pos, mass)
    t = add_time(times, "arbol", t)
    lets = exchange_lets(tree, pos, mass, theta, comm)  # incluye construir los LET que se envían
    t = add_time(times, "comunicacion", t)
    acc, n_inter = compute_accelerations(tree, pos, mass, pos, theta, eps)
    for let_tree, let_pos, let_mass in lets:            # la fuerza total es la suma de la de cada árbol
        acc_let, n_inter_let = compute_accelerations(let_tree, let_pos, let_mass, pos, theta, eps)
        acc += acc_let
        n_inter += n_inter_let
    add_time(times, "recorrido", t)
    return pos, vel, mass, ids, acc, n_inter.astype(np.float64)


def warm_up(pos, vel, mass, ids, cost, partition, theta, eps, comm):
    """Primera llamada a las funciones de Numba: compila. Cada proceso usa sus primeras 64 partículas
    (Numba compila según los tipos, no según el tamaño) y el resultado y el tiempo se descartan.
    Hace las mismas colectivas que un paso normal, así que todos los procesos deben llamarla."""
    k = min(64, pos.shape[0])
    forces(pos[:k], vel[:k], mass[:k], ids[:k], cost[:k], partition, theta, eps,
           comm, dict.fromkeys(PHASES, 0.0))


def gather_rows(local, comm):
    """Junta en el rank 0 las filas de todos los procesos. -> float64[N, columnas] en el rank 0, None en
    los demás. Solo para las salidas (--dump-forces, --energy-log), no dentro del ciclo medido.

    Comunicación (colectivas; deadlock si un proceso no las llama):
      gather  : cuántas filas tiene cada proceso (objeto pequeño, con pickle). Bloquea al rank 0 hasta que
                todos envían; los demás pueden seguir apenas envían.
      Gatherv : las filas, cantidades distintas por proceso. Los dos lados del if la llaman: el rank 0
                con búfer de recepción y los demás sin él. Un if que dejara a un lado sin llamarla
                colgaría al rank 0.
    """
    local = np.ascontiguousarray(local, dtype=np.float64)
    n_cols = local.shape[1]
    counts = comm.gather(local.shape[0], root=0)
    if comm.Get_rank() == 0:
        counts = np.array(counts, dtype=np.int64)
        rows = np.empty((int(counts.sum()), n_cols))
        comm.Gatherv(local, [rows, counts * n_cols], root=0)
        return rows
    comm.Gatherv(local, None, root=0)
    return None


def max_times(times, comm):
    """Tiempo de cada fase en el proceso MÁS LENTO (es el que decide cuánto dura el paso).
    -> dict fase -> segundos en el rank 0, None en los demás.

    Comunicación: Reduce(MAX) al rank 0 (colectiva; deadlock si un proceso no la llama).
    """
    local = np.array([times[phase] for phase in PHASES])
    slowest = np.empty_like(local)
    comm.Reduce(local, slowest, op=MPI.MAX, root=0)
    if comm.Get_rank() == 0:
        return dict(zip(PHASES, slowest))
    return None


def write_timing(path, n, n_procs, times):
    """--timing: CSV version,N,P,fase,segundos (segundos = suma de todos los pasos, sin calentamiento,
    del proceso más lento en cada fase). Solo lo llama el rank 0."""
    with open(path, "w") as f:
        f.write("version,N,P,fase,segundos\n")
        for phase in PHASES:
            f.write(f"mpi,{n},{n_procs},{phase},{times[phase]:.6f}\n")


def write_forces(path, acc, ids, comm):
    """--dump-forces: aceleraciones en el orden del archivo de entrada. Todos los procesos la llaman.

    Cada proceso aporta filas (id, ax, ay, az); en el rank 0, acc_orig[id] = (ax, ay, az) devuelve cada
    fila a su lugar original. %.17g guarda el float64 exacto (verify.py compara con tolerancias finas).
    """
    rows = gather_rows(np.column_stack((ids, acc)), comm)
    if comm.Get_rank() == 0:
        acc_orig = np.empty((rows.shape[0], 3))
        acc_orig[rows[:, 0].astype(np.int64)] = rows[:, 1:4]
        np.savetxt(path, acc_orig, fmt="%.17g")


def energy_row(step, pos, vel, mass, eps, comm):
    """(step, K, U, E) en el rank 0, None en los demás. Todos los procesos la llaman.
    U es O(N²) y necesita todas las posiciones: se juntan en el rank 0 (solo para N pequeño)."""
    rows = gather_rows(np.column_stack((pos, vel, mass)), comm)
    if comm.Get_rank() != 0:
        return None
    all_pos = np.ascontiguousarray(rows[:, 0:3])
    all_vel = np.ascontiguousarray(rows[:, 3:6])
    all_mass = np.ascontiguousarray(rows[:, 6])
    k = kinetic_energy(all_vel, all_mass)
    u = potential_energy(all_pos, all_mass, eps)
    return step, k, u, k + u


def report_load(ids, cost, comm):
    """Imprime en el rank 0 las partículas y el costo de cada proceso: muestra el balance de carga.
    Comunicación: gather al rank 0 (colectiva)."""
    loads = comm.gather((ids.shape[0], float(cost.sum())), root=0)
    if comm.Get_rank() == 0:
        costs = [c for _, c in loads]
        print("Carga por proceso en el último paso (partículas, interacciones):")
        for rank, (n_local, c) in enumerate(loads):
            print(f"  rank {rank}: {n_local:7d} partículas, {c:12.0f} interacciones")
        print(f"  desbalance (máximo / promedio) = {max(costs) / (sum(costs) / len(costs)):.3f}")


def write_energy(path, rows):
    """--energy-log: CSV step,K,U,E con todos los dígitos (verify.py compara E0 con tolerancia 1e-8)."""
    with open(path, "w") as f:
        f.write("step,K,U,E\n")
        for step, k, u, e in rows:
            f.write(f"{step},{k:.17g},{u:.17g},{e:.17g}\n")


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    n_procs = comm.Get_size()
    # Las condiciones sobre args son iguales en todos los procesos, así que todos toman el mismo camino
    # y llaman a las mismas colectivas. Solo la E/S va dentro de "if rank == 0".

    # El rank 0 lee el archivo; los demás empiezan sin partículas.
    if rank == 0:
        pos, vel, mass = read_input(args.input)
    else:
        pos, vel, mass = np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    n = comm.bcast(pos.shape[0], root=0)        # Bcast: colectiva; todos esperan al rank 0
    ids = np.arange(pos.shape[0])               # en el rank 0: 0..N-1 (índice en el archivo)
    if rank == 0:
        print(f"N = {n}, P = {n_procs}, partición = {args.partition}, pasos = {args.steps}, "
              f"dt = {args.dt}, theta = {args.theta}, eps = {args.eps}")

    # Con N grande no se reporta energía: U es O(N²). La condición usa n, que todos recibieron en el
    # bcast, así que todos los procesos dejan de llamar a energy_row a la vez (sin deadlock).
    if args.energy_log and n > MAX_N_ENERGY:
        if rank == 0:
            print(f"Aviso: N = {n} > {MAX_N_ENERGY}; no se calcula U ni se escribe {args.energy_log}")
        args.energy_log = None

    # Reparto inicial: es una migración desde el rank 0 con costo 1 (por número de partículas). No se mide.
    cost = np.ones(pos.shape[0])
    pos, vel, mass, ids, cost, _, _ = redistribute(pos, vel, mass, ids, cost, args.partition, comm,
                                                   dict.fromkeys(PHASES, 0.0))
    warm_up(pos, vel, mass, ids, cost, args.partition, args.theta, args.eps, comm)
    comm.Barrier()                              # todos empiezan a medir juntos
    times = dict.fromkeys(PHASES, 0.0)
    start_total = time.perf_counter()

    # Paso 0: fuerzas iniciales (KDK necesita la aceleración antes del primer kick).
    pos, vel, mass, ids, acc, cost = forces(pos, vel, mass, ids, cost, args.partition,
                                            args.theta, args.eps, comm, times)
    if args.dump_forces:
        write_forces(args.dump_forces, acc, ids, comm)
    energy_rows = []
    if args.energy_log:
        energy_rows.append(energy_row(0, pos, vel, mass, args.eps, comm))

    # Leapfrog kick-drift-kick. kick y drift son locales: cada proceso mueve solo sus partículas.
    half_dt = 0.5 * args.dt
    for step in range(1, args.steps + 1):
        t = time.perf_counter()
        kick(vel, acc, half_dt)                 # medio paso de velocidad con las fuerzas viejas
        drift(pos, vel, args.dt)                # paso completo de posición
        add_time(times, "integracion", t)
        pos, vel, mass, ids, acc, cost = forces(pos, vel, mass, ids, cost, args.partition,
                                                args.theta, args.eps, comm, times)
        t = time.perf_counter()
        kick(vel, acc, half_dt)                 # medio paso con las fuerzas nuevas (mismo orden que vel)
        add_time(times, "integracion", t)
        if args.energy_log:                     # la energía no se mide: es solo verificación
            energy_rows.append(energy_row(step, pos, vel, mass, args.eps, comm))
    elapsed = time.perf_counter() - start_total

    slowest = max_times(times, comm)
    if rank == 0 and args.energy_log:
        write_energy(args.energy_log, energy_rows)
    if rank == 0 and args.timing:
        write_timing(args.timing, n, n_procs, slowest)
    if rank == 0:
        print(f"Terminado: {args.steps} pasos en {elapsed:.2f} s. Proceso más lento por fase: "
              + ", ".join(f"{p} {slowest[p]:.2f} s" for p in PHASES))
    report_load(ids, cost, comm)


if __name__ == "__main__":
    # Si un proceso lanza una excepción y termina, los demás se quedan esperando para siempre en la
    # siguiente colectiva (deadlock: el programa se cuelga sin mostrar nada). Abort termina a TODOS los
    # procesos, así el error se ve y mpirun sale con código distinto de 0.
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        MPI.COMM_WORLD.Abort(1)
