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
