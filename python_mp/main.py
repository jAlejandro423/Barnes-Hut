"""Barnes-Hut con multiprocessing: un proceso padre y P trabajadores que calculan las fuerzas.

Reparto del trabajo en cada paso:
  padre        lee el archivo, ordena por Morton, integra (kick/drift) y escribe las salidas.
  trabajadores calculan la aceleración de un tramo contiguo [lo, hi) del arreglo ordenado.
               Los tramos tienen el mismo costo acumulado (interacciones del paso anterior).

Las posiciones y masas ordenadas, y las salidas (acc, cost), están en multiprocessing.shared_memory:
los trabajadores las leen y escriben sin copiarlas. Por cada Pipe solo viajan mensajes pequeños.

Las dos estrategias (--strategy) solo se diferencian en QUIÉN construye el árbol:
  shared  el padre construye el árbol y copia sus 9 arreglos a memoria compartida; los trabajadores
          solo lo recorren. Costo: construcción en serie (los trabajadores esperan) + copia del árbol.
  local   cada trabajador construye su propio árbol completo con las posiciones compartidas.
          Costo: el mismo trabajo repetido P veces y P copias del árbol en memoria.

Uso:
    python python_mp/main.py --input data/u20k.txt --workers 4 --strategy local --timing t.csv
"""
import argparse
import multiprocessing
import os
import sys
import time
from multiprocessing import shared_memory

import numpy as np

# Raíz del repo calculada desde este archivo: funciona desde cualquier carpeta.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from core_py.integrate import drift, kick, kinetic_energy, potential_energy     # noqa: E402
from core_py.morton import cube_from_bounds, local_bounds, morton_codes, morton_order  # noqa: E402
from core_py.traverse import compute_accelerations                              # noqa: E402
from core_py.tree import Tree, build_tree, compute_mass_com                     # noqa: E402

PHASES = ["ordenamiento", "arbol", "recorrido", "integracion", "comunicacion"]

MAX_N_ENERGY = 5000     # PUNTO DE MODIFICACIÓN: tope de N para --energy-log (U es O(N²)). Mismo valor
                        # que MAX_N_ENERGY en mpi/main.py, BH_MAX_N_ENERGY en core_c y el --n de verify.py.

# Tipo y columnas de cada arreglo del árbol (los 9 campos de Tree, en el mismo orden).
TREE_LAYOUT = {
    "node_center": (np.float64, 3), "node_half": (np.float64, 0), "node_mass": (np.float64, 0),
    "node_com": (np.float64, 3), "node_first_child": (np.int64, 0), "node_n_children": (np.int64, 0),
    "node_body_start": (np.int64, 0), "node_body_count": (np.int64, 0), "node_next": (np.int64, 0),
}


def parse_args():
    """CLI común a todas las versiones (ver CLAUDE.md raíz) más --strategy, propio de esta versión."""
    parser = argparse.ArgumentParser(description="Barnes-Hut, versión multiprocessing.")
    parser.add_argument("--input", required=True, help="archivo de 7 columnas: x y z vx vy vz m")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dt", type=float, default=1e-3)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=1, help="procesos trabajadores")
    parser.add_argument("--partition", default="morton", help="se ignora: el reparto es por costo")
    parser.add_argument("--dump-forces", help="aceleraciones del paso 0, N×3, en el orden de entrada")
    parser.add_argument("--energy-log", help="CSV step,K,U,E (U es O(N²): solo para N pequeño)")
    parser.add_argument("--timing", help="CSV version,N,P,fase,segundos")
    # PUNTO DE MODIFICACIÓN: estrategia para el árbol (ver el docstring del módulo).
    parser.add_argument("--strategy", choices=["shared", "local"], default="shared")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers debe ser al menos 1")
    return args


def read_input(path):
    """-> (pos float64[N,3], vel float64[N,3], mass float64[N]) contiguos."""
    data = np.loadtxt(path, ndmin=2)
    return (np.ascontiguousarray(data[:, 0:3]), np.ascontiguousarray(data[:, 3:6]),
            np.ascontiguousarray(data[:, 6]))


# ---------------------------------------------------------------------------------------------------
# Memoria compartida. Un "bloque" es un SharedMemory más un arreglo de NumPy que usa su memoria.
# Al trabajador se le pasa la descripción (nombre, forma, tipo) y él abre el mismo bloque.
# ---------------------------------------------------------------------------------------------------

def create_block(shape, dtype):
    """Crea un bloque compartido. -> (shm, arreglo, descripción para los trabajadores)."""
    n_bytes = max(1, int(np.prod(shape)) * np.dtype(dtype).itemsize)
    shm = shared_memory.SharedMemory(create=True, size=n_bytes)
    array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return shm, array, (shm.name, shape, np.dtype(dtype).str)


def attach_block(spec):
    """Abre en un trabajador un bloque creado por el padre. -> (shm, arreglo).

    track=False: el trabajador no es dueño del bloque; si lo registrara, al terminar lo borraría o
    avisaría de una "fuga". Solo el padre lo borra (unlink).
    """
    name, shape, dtype = spec
    shm = shared_memory.SharedMemory(name=name, track=False)
    return shm, np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)


def create_tree_blocks(capacity):
    """Bloques para los 9 arreglos del árbol con espacio para `capacity` nodos (estrategia shared).
    -> (lista de shm, dict campo -> arreglo, dict campo -> descripción)."""
    shms, arrays, specs = [], {}, {}
    for field, (dtype, cols) in TREE_LAYOUT.items():
        shape = (capacity, cols) if cols else (capacity,)
        shm, arrays[field], specs[field] = create_block(shape, dtype)
        shms.append(shm)
    return shms, arrays, specs


def release(shms, unlink):
    """Cierra los bloques; el padre además los borra del sistema (unlink)."""
    for shm in shms:
        shm.close()
        if unlink:
            shm.unlink()


# ---------------------------------------------------------------------------------------------------
# Reparto por costo
# ---------------------------------------------------------------------------------------------------

def split_by_cost(cost, n_parts):
    """Corta el arreglo ordenado en n_parts tramos contiguos de costo acumulado parecido.

    cost: interacciones de cada partícula en el paso anterior (en el orden actual). Un costo < 1
    (primer paso) cuenta como 1, así el primer reparto es por número de partículas.
    -> bounds int64[n_parts + 1]: el trabajador w calcula [bounds[w], bounds[w + 1]).

    PUNTO DE MODIFICACIÓN: balanceo de carga. Alternativa ingenua: np.linspace(0, N, n_parts + 1)
    (mismo número de partículas por trabajador), que con cúmulos densos deja trabajadores ociosos.
    """
    weights = np.maximum(cost, 1.0)
    prefix = np.cumsum(weights)
    goals = prefix[-1] * np.arange(1, n_parts) / n_parts
    cuts = np.searchsorted(prefix, goals)
    return np.concatenate(([0], cuts, [cost.shape[0]])).astype(np.int64)


# ---------------------------------------------------------------------------------------------------
# Proceso trabajador
# ---------------------------------------------------------------------------------------------------

def worker_main(conn, strategy, particle_specs):
    """Bucle de un trabajador: espera una orden por el Pipe, calcula su tramo y responde.

    Comunicación: conn.recv() BLOQUEA hasta que el padre manda algo; conn.send() no espera respuesta.
    Orden de un paso: el padre manda a TODOS y después espera a TODOS, así nunca hay dos procesos
    esperándose mutuamente. La orden None termina el bucle.
    """
    shms = []
    blocks = {}
    for key, spec in particle_specs.items():
        shm, blocks[key] = attach_block(spec)
        shms.append(shm)
    tree_shms, tree_arrays, tree_names = [], {}, None

    while True:
        order = conn.recv()
        if order is None:
            break
        lo, hi, theta, eps, origin, size, n_nodes, tree_specs = order
        pos, mass = blocks["pos"], blocks["mass"]

        t = time.perf_counter()
        if strategy == "local":
            tree = build_tree(blocks["codes"], origin, size)        # árbol propio y completo
            compute_mass_com(tree, pos, mass)
        else:
            names = tuple(spec[0] for spec in tree_specs.values())
            if names != tree_names:                                 # el padre creó bloques nuevos
                release(tree_shms, unlink=False)
                tree_shms, tree_arrays = [], {}
                for field, spec in tree_specs.items():
                    shm, tree_arrays[field] = attach_block(spec)
                    tree_shms.append(shm)
                tree_names = names
            tree = Tree(*(tree_arrays[field][:n_nodes] for field in Tree._fields))
        t_tree = time.perf_counter() - t

        t = time.perf_counter()
        acc, cost = compute_accelerations(tree, pos, mass, pos[lo:hi], theta, eps)
        blocks["acc"][lo:hi] = acc                                  # cada trabajador escribe solo
        blocks["cost"][lo:hi] = cost                                # su tramo: no hay carrera
        t_traverse = time.perf_counter() - t
        conn.send((t_tree, t_traverse))

    release(tree_shms, unlink=False)
    release(shms, unlink=False)


# ---------------------------------------------------------------------------------------------------
# Proceso padre
# ---------------------------------------------------------------------------------------------------

class Simulation:
    """Estado del padre: partículas (pos y mass en memoria compartida), trabajadores y árbol compartido.

    pos, mass, codes, acc y cost viven en bloques compartidos; vel e ids solo los usa el padre.
    Todos los arreglos de partícula están en el mismo orden (el de Morton del último paso).
    """

    def __init__(self, pos, vel, mass, n_workers, strategy):
        n = pos.shape[0]
        self.strategy = strategy
        self.n_workers = n_workers
        self.shms = []
        self.blocks = {}
        specs = {}
        for key, shape, dtype in [("pos", (n, 3), np.float64), ("mass", (n,), np.float64),
                                  ("codes", (n,), np.uint64), ("acc", (n, 3), np.float64),
                                  ("cost", (n,), np.int64)]:
            shm, self.blocks[key], specs[key] = create_block(shape, dtype)
            self.shms.append(shm)
        self.blocks["pos"][:] = pos
        self.blocks["mass"][:] = mass
        self.vel = vel.copy()
        self.ids = np.arange(n)                       # índice de cada partícula en el archivo
        self.cost = np.ones(n)                        # costo del paso anterior (1 = aún no se sabe)

        self.tree_shms, self.tree_arrays, self.tree_specs = [], {}, {}
        if strategy == "shared":
            self.tree_shms, self.tree_arrays, self.tree_specs = create_tree_blocks(2 * n + 64)

        # spawn: cada trabajador arranca un intérprete nuevo e importa este módulo. Se evita fork porque
        # copiar un proceso que ya tiene hilos (Numba) puede dejar candados tomados para siempre.
        context = multiprocessing.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n_workers):
            parent_end, child_end = context.Pipe()
            proc = context.Process(target=worker_main, args=(child_end, strategy, specs))
            proc.start()
            # El padre cierra SU copia del extremo del hijo. Si no, cuando un trabajador se cae el Pipe
            # sigue abierto (lo tiene el padre) y conn.recv() esperaría para siempre en vez de dar EOFError.
            child_end.close()
            self.conns.append(parent_end)
            self.procs.append(proc)

    def sort(self):
        """Ordena por Morton TODOS los arreglos de partícula con la misma permutación (también vel, ids y
        cost: el costo del paso anterior debe seguir a su partícula). -> (origin, size) del cubo."""
        pos = self.blocks["pos"]
        origin, size = cube_from_bounds(*local_bounds(pos))
        codes = morton_codes(pos, origin, size)
        perm = morton_order(codes)
        pos[:] = pos[perm]
        self.blocks["mass"][:] = self.blocks["mass"][perm]
        self.blocks["codes"][:] = codes[perm]
        self.vel = self.vel[perm]
        self.ids = self.ids[perm]
        self.cost = self.cost[perm]
        return origin, size

    def share_tree(self, origin, size):
        """Estrategia shared: el padre construye el árbol y lo copia a memoria compartida.
        -> (número de nodos, segundos construyendo, segundos copiando)."""
        t = time.perf_counter()
        tree = build_tree(self.blocks["codes"], origin, size)
        compute_mass_com(tree, self.blocks["pos"], self.blocks["mass"])
        t_build = time.perf_counter() - t

        t = time.perf_counter()
        n_nodes = tree.node_half.shape[0]
        if n_nodes > self.tree_arrays["node_half"].shape[0]:     # no cabe: bloques nuevos, el doble
            release(self.tree_shms, unlink=True)
            self.tree_shms, self.tree_arrays, self.tree_specs = create_tree_blocks(2 * n_nodes)
        for field in Tree._fields:
            self.tree_arrays[field][:n_nodes] = getattr(tree, field)
        return n_nodes, t_build, time.perf_counter() - t

    def forces(self, theta, eps, times):
        """Un cálculo de fuerzas: ordenar, (árbol), repartir por costo, esperar a los trabajadores.
        Deja la aceleración en self.blocks["acc"] y el costo nuevo en self.cost (orden actual)."""
        t = time.perf_counter()
        origin, size = self.sort()
        times["ordenamiento"] += time.perf_counter() - t

        n_nodes = 0
        if self.strategy == "shared":
            n_nodes, t_build, t_copy = self.share_tree(origin, size)
            times["arbol"] += t_build
            times["comunicacion"] += t_copy

        t = time.perf_counter()
        bounds = split_by_cost(self.cost, self.n_workers)
        for w, conn in enumerate(self.conns):                    # primero se manda a todos...
            conn.send((bounds[w], bounds[w + 1], theta, eps, origin, size, n_nodes, self.tree_specs))
        try:
            replies = [conn.recv() for conn in self.conns]       # ...y después se espera a todos
        except EOFError:                                         # el Pipe se cerró: el trabajador murió
            raise RuntimeError("un trabajador terminó inesperadamente (¿falta de memoria?)") from None
        wall = time.perf_counter() - t

        # El paso dura lo que tarda el trabajador más lento. Lo que sobra del tiempo de pared es espera
        # y paso de mensajes (comunicacion).
        slowest = max(replies, key=lambda r: r[0] + r[1])
        times["arbol"] += slowest[0]                             # 0 en shared: lo construye el padre
        times["recorrido"] += slowest[1]
        times["comunicacion"] += max(0.0, wall - slowest[0] - slowest[1])
        self.cost = self.blocks["cost"].astype(np.float64)

    def load_balance(self):
        """Desbalance del último paso: costo del trabajador más cargado / costo promedio."""
        bounds = split_by_cost(self.cost, self.n_workers)
        loads = [self.cost[bounds[w]:bounds[w + 1]].sum() for w in range(self.n_workers)]
        return max(loads) / (sum(loads) / len(loads))

    def close(self):
        """Termina los trabajadores y borra la memoria compartida, aunque algún trabajador haya muerto.

        Si un trabajador murió, enviarle None da BrokenPipeError. Si eso cortara close(), los demás se
        quedarían bloqueados en conn.recv() para siempre y el padre, que al salir espera a sus hijos,
        también. Por eso: se ignora el error al enviar, se espera un tiempo máximo y se fuerza el final.
        """
        try:
            for conn in self.conns:
                try:
                    conn.send(None)
                except (BrokenPipeError, OSError):
                    pass                                         # ese trabajador ya no existe
            for proc in self.procs:
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
        finally:                                                 # la memoria se libera pase lo que pase
            release(self.tree_shms, unlink=True)
            release(self.shms, unlink=True)


def energy_row(step, sim, eps):
    """(step, K, U, E) con todas las partículas (U es O(N²): solo para N pequeño)."""
    k = kinetic_energy(sim.vel, sim.blocks["mass"])
    u = potential_energy(sim.blocks["pos"], sim.blocks["mass"], eps)
    return step, k, u, k + u


def write_forces(path, sim):
    """--dump-forces: aceleraciones del paso 0 devueltas al orden del archivo con ids."""
    acc_orig = np.empty_like(sim.blocks["acc"])
    acc_orig[sim.ids] = sim.blocks["acc"]
    np.savetxt(path, acc_orig, fmt="%.17g")


def write_energy(path, rows):
    """--energy-log: CSV step,K,U,E con todos los dígitos (verify.py compara E0 con tolerancia 1e-8)."""
    with open(path, "w") as f:
        f.write("step,K,U,E\n")
        for step, k, u, e in rows:
            f.write(f"{step},{k:.17g},{u:.17g},{e:.17g}\n")


def write_timing(path, version, n, n_workers, times):
    """--timing: CSV version,N,P,fase,segundos (suma de todos los pasos, sin calentamiento)."""
    with open(path, "w") as f:
        f.write("version,N,P,fase,segundos\n")
        for phase in PHASES:
            f.write(f"{version},{n},{n_workers},{phase},{times[phase]:.6f}\n")


def main():
    args = parse_args()
    pos, vel, mass = read_input(args.input)
    n = pos.shape[0]
    version = "mp"      # la estrategia va en la columna "variante" de bench.py, como --partition en MPI
    print(f"N = {n}, P = {args.workers}, estrategia = {args.strategy}, pasos = {args.steps}, "
          f"dt = {args.dt}, theta = {args.theta}, eps = {args.eps}")
    # Con N grande no se reporta energía: U es O(N²) y con N = 200.000 tardaría más que la simulación.
    if args.energy_log and n > MAX_N_ENERGY:
        print(f"Aviso: N = {n} > {MAX_N_ENERGY}; no se calcula U ni se escribe {args.energy_log}")
        args.energy_log = None

    sim = Simulation(pos, vel, mass, args.workers, args.strategy)
    try:
        # Calentamiento: la primera llamada a Numba compila, en el padre y en cada trabajador. No se mide.
        # Solo calcula fuerzas (no mueve partículas); el costo que deja sirve para el primer reparto.
        sim.forces(args.theta, args.eps, dict.fromkeys(PHASES, 0.0))

        times = dict.fromkeys(PHASES, 0.0)
        start_total = time.perf_counter()

        # Paso 0: fuerzas iniciales (KDK necesita la aceleración antes del primer kick).
        sim.forces(args.theta, args.eps, times)
        if args.dump_forces:
            write_forces(args.dump_forces, sim)
        energy_rows = [energy_row(0, sim, args.eps)] if args.energy_log else []

        # Leapfrog kick-drift-kick. La integración la hace el padre (NumPy vectorizado).
        half_dt = 0.5 * args.dt
        for step in range(1, args.steps + 1):
            t = time.perf_counter()
            kick(sim.vel, sim.blocks["acc"], half_dt)            # medio paso con las fuerzas viejas
            drift(sim.blocks["pos"], sim.vel, args.dt)           # paso completo de posición
            times["integracion"] += time.perf_counter() - t
            sim.forces(args.theta, args.eps, times)              # reordena vel junto con pos
            t = time.perf_counter()
            kick(sim.vel, sim.blocks["acc"], half_dt)            # medio paso con las fuerzas nuevas
            times["integracion"] += time.perf_counter() - t
            if args.energy_log:                                  # la energía no se mide
                energy_rows.append(energy_row(step, sim, args.eps))
        elapsed = time.perf_counter() - start_total

        if args.energy_log:
            write_energy(args.energy_log, energy_rows)
        if args.timing:
            write_timing(args.timing, version, n, args.workers, times)
        print(f"Terminado: {args.steps} pasos en {elapsed:.2f} s. "
              + ", ".join(f"{p} {times[p]:.2f} s" for p in PHASES))
        print(f"Desbalance del último paso (más cargado / promedio): {sim.load_balance():.3f}")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
