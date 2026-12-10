# Fragmentos con bugs para simulacros

Dos errores típicos para practicar la detección en vivo. Se pueden pegar en `core_c/traverse.c` o
`core_c/tree.c` y corregir en pocos minutos. **No están aplicados al código real.**

## Bug 1 — criterio de apertura al revés

Cambiar en `accept_cell`:

```c
return size * size > theta * theta * d2;   /* BUG: > en vez de < */
```

Síntoma: las fuerzas salen mal y el número de interacciones cae mucho; con θ = 0 casi todas las
celdas se aceptan como masa puntual y el resultado se parece muy poco a la suma directa.
Corrección: `size * size < theta * theta * d2`.

Pregunta para el grupo: ¿por qué con θ = 0 este bug no da directamente la suma directa?

**Ensayo (2026-12-10, `verify.py --version omp --n 2000`):** FALLA con mediana 1.06e+00 y p99
8.41e+01 (límites 2.50e-02 y 6.25e-02) y deriva energética 1.48e+02. Con θ = 0 los números son
idénticos: con `>` la raíz se acepta siempre (dentro de la caja, d < 2·size), así que cada
partícula tiene **1 sola interacción** (media y máx = 1) sin importar θ. El E0 sigue coincidiendo
(3.1e-14) porque masa y centro de masa del árbol no cambian — fallan las fuerzas y la deriva.

## Bug 2 — salto equivocado al podar una celda

Cambiar en `bh_accel_one`, dentro de la rama de celda aceptada:

```c
node = tree->node_first_child[node];       /* BUG: abre el subárbol que se acaba de podar */
```

Síntoma: la aceleración cuenta dos veces (o más) las mismas celdas; la mediana del error relativo
sube aunque la energía siga más o menos estable. Corrección: `node = tree->node_next[node]`.

Pregunta para el grupo: ¿cómo se detectaría esto mirando solo `cost` y no las fuerzas?

**Ensayo (2026-12-10, `verify.py --version omp --n 2000`):** FALLA con mediana 1.77e+00 y p99
3.62e+00 (límites 2.50e-02 y 6.25e-02) y deriva 1.15e-01 — mucho menor que la del Bug 1, así que
la energía se ve "casi bien". Lo que delata el bug es el costo: **2892 interacciones por
partícula** contra 245 de la corrida sana (12×), y la corrida tarda 5.0 s contra 1.7 s. El E0
también coincide (3.1e-14).
