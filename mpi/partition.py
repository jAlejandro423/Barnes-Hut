"""Reparto de partículas entre procesos MPI.

--partition morton: la curva de Morton se corta en P tramos con el mismo costo total. El proceso r es
dueño de los códigos en [cortes[r-1], cortes[r]) (el primero empieza en 0 y el último no tiene fin).
--partition orb: bisección recursiva del espacio (planos perpendiculares al eje más largo) por costo.
Costo de una partícula = interacciones que evaluó en el paso anterior (1 en el paso 0).
Las dos estrategias solo deciden el destino de cada partícula; la migración (migrate) es la misma.
"""
import os
import sys

import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core_py.morton import cube_from_bounds, local_bounds   # noqa: E402


def global_cube(pos, comm):
    """Cubo que contiene las partículas de TODOS los procesos. -> (origin float64[3], size float).

    Todos los procesos deben usar el mismo cubo: si no, la misma posición tendría códigos de Morton
    distintos en cada proceso y los cortes de la curva no significarían nada.

    Comunicación (colectivas y bloqueantes; deadlock si un proceso no las llama):
      Allreduce(MIN) de las esquinas mínimas y Allreduce(MAX) de las máximas. Todos reciben el resultado.
    Un proceso sin partículas aporta lo = +inf y hi = -inf, que no cambian ni el mínimo ni el máximo
    (local_bounds fallaría con un arreglo vacío).
    """
    if pos.shape[0] > 0:
        lo, hi = local_bounds(pos)
    else:
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
    lo_global = np.empty(3)
    hi_global = np.empty(3)
    comm.Allreduce(lo, lo_global, op=MPI.MIN)
    comm.Allreduce(hi, hi_global, op=MPI.MAX)
    return cube_from_bounds(lo_global, hi_global)


def splitters_from_costs(all_codes, all_cost, n_parts):
    """Cortes de la curva para que cada tramo tenga ~1/n_parts del costo total. Sin MPI.

    all_codes uint64[N], all_cost float64[N] (de TODAS las partículas, en cualquier orden)
    -> cortes uint64[n_parts - 1], no decrecientes.

    Se ordena por código, se acumula el costo y el corte k es el código de la primera partícula cuyo
    costo acumulado pasa de k·total/n_parts: esa partícula y las siguientes van al proceso k.
    Si una sola partícula cuesta más que total/n_parts, dos cortes pueden coincidir y un proceso queda
    vacío: el resto del código lo soporta.

    PUNTO DE MODIFICACIÓN: balanceo de carga. Con all_cost = 1 para todas, el reparto es por número de
    partículas (lo ingenuo que castigan las distribuciones concentradas).
    """
    order = np.argsort(all_codes, kind="stable")
    codes_sorted = all_codes[order]
    cumulative = np.cumsum(all_cost[order])
    total = cumulative[-1]
    targets = total * np.arange(1, n_parts) / n_parts
    first_over = np.searchsorted(cumulative, targets, side="right")   # primer índice con acumulado > objetivo
    first_over = np.minimum(first_over, len(codes_sorted) - 1)         # por si el costo total fuera 0
    return codes_sorted[first_over]


def gather_codes_and_costs(codes, cost, comm):
    """Junta en TODOS los procesos los códigos y costos de todas las partículas.

    -> (all_codes uint64[N], all_cost float64[N]), en orden de rank.
    Después cada proceso llama a splitters_from_costs con los mismos datos y obtiene los mismos cortes,
    así que no hace falta un Bcast.

    Comunicación (las tres llamadas son colectivas y bloqueantes: nadie sigue hasta que todos llegan):
      allgather  : cuántas partículas tiene cada proceso (objeto Python pequeño, con pickle).
      Allgatherv : los códigos (uint64). Van aparte de los costos porque 63 bits no caben exactos en float64.
      Allgatherv : los costos (float64).
    Deadlock si algún proceso no llega a estas llamadas (p. ej. un return cuando no tiene partículas);
    por eso un proceso vacío participa igual, con arreglos de tamaño 0.
    """
    counts = np.array(comm.allgather(codes.shape[0]), dtype=np.int64)
    n_total = int(counts.sum())
    all_codes = np.empty(n_total, dtype=np.uint64)
    all_cost = np.empty(n_total, dtype=np.float64)
    comm.Allgatherv(np.ascontiguousarray(codes, dtype=np.uint64), [all_codes, counts])
    comm.Allgatherv(np.ascontiguousarray(cost, dtype=np.float64), [all_cost, counts])
    return all_codes, all_cost


def destinations(codes, splitters):
    """Proceso dueño de cada partícula: el tramo donde cae su código. -> int64[n_local].

    side="right": un código igual a un corte pertenece al tramo de la derecha (ver splitters_from_costs).
    """
    return np.searchsorted(splitters, codes, side="right")


def longest_axis(pos):
    """Eje (0 = x, 1 = y, 2 = z) en el que la caja de estas partículas es más larga.

    PUNTO DE MODIFICACIÓN: eje de corte de ORB. Alternativas: alternar x, y, z según el nivel, o el eje
    de mayor varianza (menos sensible a unas pocas partículas lejanas que estiran la caja).
    """
    extent = pos.max(axis=0) - pos.min(axis=0)
    return int(np.argmax(extent))


def orb_split(all_pos, all_cost, idx, first_proc, n_procs, dest):
    """Bisección recursiva: reparte las partículas idx entre los procesos first_proc .. first_proc+n_procs-1.

    Escribe el proceso de cada partícula en dest[idx]. Se corta con un plano perpendicular al eje más
    largo, en la coordenada donde el costo acumulado llega a la fracción de la mitad izquierda
    (n_left / n_procs; con P impar las mitades no son iguales). Profundidad: log2(P) niveles.
    """
    if idx.shape[0] == 0:               # grupo sin partículas: sus procesos quedan vacíos
        return
    if n_procs == 1:
        dest[idx] = first_proc
        return
    n_left = n_procs // 2
    axis = longest_axis(all_pos[idx])
    order = idx[np.argsort(all_pos[idx, axis], kind="stable")]      # idx ordenado por la coordenada
    cumulative = np.cumsum(all_cost[order])
    target = cumulative[-1] * n_left / n_procs
    cut = np.searchsorted(cumulative, target, side="right")         # misma regla que los cortes de Morton
    orb_split(all_pos, all_cost, order[:cut], first_proc, n_left, dest)
    orb_split(all_pos, all_cost, order[cut:], first_proc + n_left, n_procs - n_left, dest)


def orb_destinations(all_pos, all_cost, n_parts):
    """--partition orb: proceso de cada partícula por bisección recursiva del espacio según el costo. Sin MPI.

    all_pos float64[N,3], all_cost float64[N] (de TODAS las partículas) -> dest int64[N].
    Cada proceso queda con una caja compacta del espacio (a diferencia de un tramo de Morton).
    """
    dest = np.zeros(all_pos.shape[0], dtype=np.int64)
    orb_split(all_pos, all_cost, np.arange(all_pos.shape[0]), 0, n_parts, dest)
    return dest


def gather_positions_and_costs(pos, cost, comm):
    """Junta en TODOS los procesos las posiciones y costos de todas las partículas (para ORB).

    -> (all_pos float64[N,3], all_cost float64[N], offset): en orden de rank; las partículas de este
    proceso son all_pos[offset : offset + n_local].

    Comunicación (colectivas y bloqueantes; deadlock si un proceso no las llama):
      allgather  : cuántas partículas tiene cada proceso.
      Allgatherv : las posiciones (3 float64 por partícula: los conteos van × 3).
      Allgatherv : los costos.
    """
    counts = np.array(comm.allgather(pos.shape[0]), dtype=np.int64)
    offset = int(counts[:comm.Get_rank()].sum())
    all_pos = np.empty((int(counts.sum()), 3))
    all_cost = np.empty(int(counts.sum()))
    comm.Allgatherv(np.ascontiguousarray(pos, dtype=np.float64), [all_pos, counts * 3])
    comm.Allgatherv(np.ascontiguousarray(cost, dtype=np.float64), [all_cost, counts])
    return all_pos, all_cost, offset


PACK_COLUMNS = 9    # x y z | vx vy vz | m | id | costo


def pack_particles(pos, vel, mass, ids, cost):
    """Une los arreglos de partícula en una sola matriz float64[n, 9], para enviarla con UNA llamada.

    ids viaja como float64: es exacto hasta 2^53, muy por encima de N = 200.000.
    """
    return np.column_stack((pos, vel, mass, ids, cost)).astype(np.float64)


def unpack_particles(packed):
    """Inverso de pack_particles. -> (pos, vel, mass, ids int64, cost), arreglos contiguos."""
    pos = np.ascontiguousarray(packed[:, 0:3])
    vel = np.ascontiguousarray(packed[:, 3:6])
    mass = np.ascontiguousarray(packed[:, 6])
    ids = packed[:, 7].astype(np.int64)
    cost = np.ascontiguousarray(packed[:, 8])
    return pos, vel, mass, ids, cost


def migrate(pos, vel, mass, ids, cost, dest, comm):
    """Envía cada partícula al proceso dest[i] y devuelve las partículas que llegaron a este proceso.

    -> (pos, vel, mass, ids, cost), sin orden particular (después se ordenan por Morton).

    Comunicación (las dos llamadas son colectivas y bloqueantes):
      Alltoall  : cada proceso le dice a cada otro cuántas partículas le va a mandar (1 entero por par).
                  Sin esto el receptor no sabría de qué tamaño reservar el búfer.
      Alltoallv : las partículas empaquetadas. Cantidades distintas por destino (la "v"); los conteos
                  van en número de float64 (partículas × 9).
    Deadlock si un proceso no llama a alguna de las dos. Si los conteos no coinciden entre emisor y
    receptor (send_counts[j] del proceso i distinto de recv_counts[i] del proceso j), MPI da error de
    truncamiento o se cuelga: por eso los conteos de recepción salen del Alltoall, no se calculan aparte.
    """
    n_procs = comm.Get_size()
    order = np.argsort(dest, kind="stable")             # las de cada destino quedan contiguas
    send = pack_particles(pos[order], vel[order], mass[order], ids[order], cost[order])
    send_counts = np.bincount(dest, minlength=n_procs).astype(np.int64)

    recv_counts = np.empty(n_procs, dtype=np.int64)
    comm.Alltoall(send_counts, recv_counts)

    recv = np.empty((int(recv_counts.sum()), PACK_COLUMNS))
    comm.Alltoallv([send, send_counts * PACK_COLUMNS], [recv, recv_counts * PACK_COLUMNS])
    return unpack_particles(recv)
