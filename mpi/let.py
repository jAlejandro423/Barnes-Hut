"""Locally essential tree (LET): la parte de mi árbol que otro proceso necesita para calcular sus fuerzas.

Cada proceso poda su árbol local para cada uno de los demás (según la caja de las partículas del otro)
y se lo envía. El receptor recorre su árbol y cada LET recibido con la misma compute_accelerations y suma.
Nunca se envía el árbol completo.
"""
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core_py.tree import Tree, link_next   # noqa: E402


@njit
def min_dist2_to_box(x, y, z, box_lo, box_hi):
    """Distancia² mínima del punto (x, y, z) a la caja [box_lo, box_hi] (0 si está dentro)."""
    d2 = 0.0
    for d, value in enumerate((x, y, z)):
        if value < box_lo[d]:
            d2 += (box_lo[d] - value) ** 2
        elif value > box_hi[d]:
            d2 += (value - box_hi[d]) ** 2
    return d2


@njit
def can_prune(tree, node, box_lo, box_hi, theta):
    """¿El receptor aceptaría este nodo para CUALQUIER partícula de su caja? -> bool.

    Mismo criterio que accept_cell, (2·half)² < θ²·d², pero con la distancia mínima a la caja:
    si se acepta en el punto más cercano, se acepta en todos.

    PUNTO DE MODIFICACIÓN: criterio del LET. Debe ser al menos tan exigente como el criterio de
    traverse.py; si podara un nodo que el receptor habría abierto, el error ya no estaría acotado por θ.
    """
    size = 2.0 * tree.node_half[node]
    d2 = min_dist2_to_box(tree.node_com[node, 0], tree.node_com[node, 1], tree.node_com[node, 2],
                          box_lo, box_hi)
    return size * size < theta * theta * d2


@njit
def build_let(tree, src_pos, src_mass, box_lo, box_hi, theta):
    """Poda mi árbol para un proceso cuyas partículas están en la caja [box_lo, box_hi].

    -> (let_tree, let_pos float64[K,3], let_mass float64[K]): un Tree independiente con sus partículas.

    Se recorre por niveles, como build_tree, para que los hijos de cada nodo queden contiguos:
        nodo interno aceptado en la caja -> pseudo-hoja (masa y centro de masa, sin partículas)
        nodo interno no aceptado         -> viaja como interno (con masa y centro de masa) y se agregan
                                            TODOS sus hijos
        hoja con partículas              -> viaja con sus partículas (las hojas nunca se podan)
    Así el receptor obtiene exactamente las mismas aceleraciones que si recorriera mi árbol completo.
    """
    m = tree.node_half.shape[0]
    center = np.zeros((m, 3))
    half = np.zeros(m)
    mass = np.zeros(m)
    com = np.zeros((m, 3))
    first_child = np.full(m, -1, dtype=np.int64)
    n_children = np.zeros(m, dtype=np.int64)
    body_start = np.zeros(m, dtype=np.int64)
    body_count = np.zeros(m, dtype=np.int64)
    original = np.zeros(m, dtype=np.int64)     # original[i] = índice en mi árbol del nodo i del LET
    let_pos = np.zeros((src_pos.shape[0], 3))
    let_mass = np.zeros(src_pos.shape[0])

    original[0] = 0
    n_nodes = 1
    n_bodies = 0
    i = 0
    while i < n_nodes:
        node = original[i]
        for d in range(3):
            center[i, d] = tree.node_center[node, d]
            com[i, d] = tree.node_com[node, d]
        half[i] = tree.node_half[node]
        mass[i] = tree.node_mass[node]

        if tree.node_n_children[node] == 0:                 # hoja: se copian sus partículas
            start = tree.node_body_start[node]
            count = tree.node_body_count[node]
            body_start[i] = n_bodies
            body_count[i] = count
            for b in range(start, start + count):
                for d in range(3):
                    let_pos[n_bodies, d] = src_pos[b, d]
                let_mass[n_bodies] = src_mass[b]
                n_bodies += 1
        elif can_prune(tree, node, box_lo, box_hi, theta):  # pseudo-hoja: queda masa y centro de masa
            pass                                            # n_children = 0 y body_count = 0
        else:                                               # se abre: todos los hijos, contiguos
            first_child[i] = n_nodes
            n_children[i] = tree.node_n_children[node]
            first = tree.node_first_child[node]
            for c in range(first, first + tree.node_n_children[node]):
                original[n_nodes] = c
                n_nodes += 1
        i += 1

    let_tree = Tree(
        center[:n_nodes].copy(), half[:n_nodes].copy(), mass[:n_nodes].copy(), com[:n_nodes].copy(),
        first_child[:n_nodes].copy(), n_children[:n_nodes].copy(),
        body_start[:n_nodes].copy(), body_count[:n_nodes].copy(), np.full(n_nodes, -1, dtype=np.int64),
    )
    link_next(let_tree)
    return let_tree, let_pos[:n_bodies].copy(), let_mass[:n_bodies].copy()


NODE_COLUMNS = 12   # center(3) half mass com(3) | first_child n_children body_start body_count
BODY_COLUMNS = 4    # x y z m


def pack_let(let_tree, let_pos, let_mass):
    """Un LET en un solo búfer float64 1D: primero los nodos [M, 12], después las partículas [K, 4].

    Los enteros viajan como float64 (exactos hasta 2^53). node_next no viaja: el receptor lo recalcula.
    """
    t = let_tree
    nodes = np.column_stack((t.node_center, t.node_half, t.node_mass, t.node_com,
                             t.node_first_child, t.node_n_children, t.node_body_start, t.node_body_count))
    bodies = np.column_stack((let_pos, let_mass))
    return np.concatenate((nodes.ravel(), bodies.ravel())).astype(np.float64)


def unpack_let(buffer, n_nodes, n_bodies):
    """Inverso de pack_let. -> (let_tree, let_pos, let_mass), con node_next recalculado por link_next."""
    nodes = buffer[:n_nodes * NODE_COLUMNS].reshape(n_nodes, NODE_COLUMNS)
    bodies = buffer[n_nodes * NODE_COLUMNS:].reshape(n_bodies, BODY_COLUMNS)
    let_tree = Tree(
        np.ascontiguousarray(nodes[:, 0:3]), np.ascontiguousarray(nodes[:, 3]),
        np.ascontiguousarray(nodes[:, 4]), np.ascontiguousarray(nodes[:, 5:8]),
        nodes[:, 8].astype(np.int64), nodes[:, 9].astype(np.int64),
        nodes[:, 10].astype(np.int64), nodes[:, 11].astype(np.int64),
        np.full(n_nodes, -1, dtype=np.int64),
    )
    link_next(let_tree)
    return let_tree, np.ascontiguousarray(bodies[:, 0:3]), np.ascontiguousarray(bodies[:, 3])


def domain_boxes(pos, comm):
    """Caja de las partículas de cada proceso, en todos los procesos. -> float64[P, 6] (lo, hi).

    Comunicación: Allgather (colectiva y bloqueante; deadlock si un proceso no la llama).
    Un proceso vacío aporta lo = +inf, hi = -inf: nadie le envía LET.
    """
    if pos.shape[0] > 0:
        mine = np.concatenate((pos.min(axis=0), pos.max(axis=0)))
    else:
        mine = np.concatenate((np.full(3, np.inf), np.full(3, -np.inf)))
    boxes = np.empty((comm.Get_size(), 6))
    comm.Allgather(mine, boxes)
    return boxes


def exchange_lets(tree, src_pos, src_mass, theta, comm):
    """Envía a cada proceso el LET que necesita y recibe los de los demás.

    -> lista de (let_tree, let_pos, let_mass) recibidos (sin el propio ni los vacíos).

    Comunicación (todas colectivas y bloqueantes; deadlock si un proceso no llega a alguna):
      Allgather : cajas de todos los procesos (domain_boxes).
      Alltoall  : cuántos nodos y partículas le mando a cada uno (2 enteros por par). El receptor los
                  necesita para reservar el búfer y para saber dónde termina cada LET.
      Alltoallv : los LET empaquetados, un tramo por destino, de tamaños distintos.
    """
    rank = comm.Get_rank()
    n_procs = comm.Get_size()
    boxes = domain_boxes(src_pos, comm)

    send_sizes = np.zeros((n_procs, 2), dtype=np.int64)     # (nodos, partículas) por destino
    buffers = []
    for dest in range(n_procs):
        lo, hi = boxes[dest, :3], boxes[dest, 3:]
        # Nada que enviar: a mí mismo, a un proceso vacío (no tiene a quién calcularle fuerzas) o si yo
        # estoy vacío (mi árbol es una raíz sin masa: sumaría una interacción falsa al costo del otro).
        if dest == rank or np.any(lo > hi) or src_pos.shape[0] == 0:
            buffers.append(np.empty(0))
            continue
        let_tree, let_pos, let_mass = build_let(tree, src_pos, src_mass, lo, hi, theta)
        send_sizes[dest] = (let_tree.node_half.shape[0], let_pos.shape[0])
        buffers.append(pack_let(let_tree, let_pos, let_mass))

    recv_sizes = np.empty((n_procs, 2), dtype=np.int64)
    comm.Alltoall(send_sizes, recv_sizes)

    send_counts = np.array([b.shape[0] for b in buffers], dtype=np.int64)
    recv_counts = recv_sizes[:, 0] * NODE_COLUMNS + recv_sizes[:, 1] * BODY_COLUMNS
    send = np.concatenate(buffers)
    recv = np.empty(int(recv_counts.sum()))
    comm.Alltoallv([send, send_counts], [recv, recv_counts])

    received = []
    offset = 0
    for source in range(n_procs):
        n_nodes, n_bodies = recv_sizes[source]
        if n_nodes > 0:
            received.append(unpack_let(recv[offset:offset + recv_counts[source]], n_nodes, n_bodies))
        offset += recv_counts[source]
    return received
