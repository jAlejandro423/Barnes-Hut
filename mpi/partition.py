"""Reparto de partículas entre procesos MPI.

--partition morton: la curva de Morton se corta en P tramos con el mismo costo total. El proceso r es
dueño de los códigos en [cortes[r-1], cortes[r]) (el primero empieza en 0 y el último no tiene fin).
Costo de una partícula = interacciones que evaluó en el paso anterior (1 en el paso 0).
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


def morton_splitters(codes, cost, comm):
    """Cortes de la curva de Morton por costo. Todos los procesos obtienen los mismos cortes
    (mismos datos y mismo cálculo), así que no hace falta un Bcast.

    codes uint64[n_local], cost float64[n_local] -> cortes uint64[P - 1].
    """
    all_codes, all_cost = gather_codes_and_costs(codes, cost, comm)
    return splitters_from_costs(all_codes, all_cost, comm.Get_size())


def destinations(codes, splitters):
    """Proceso dueño de cada partícula: el tramo donde cae su código. -> int64[n_local].

    side="right": un código igual a un corte pertenece al tramo de la derecha (ver splitters_from_costs).
    """
    return np.searchsorted(splitters, codes, side="right")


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
