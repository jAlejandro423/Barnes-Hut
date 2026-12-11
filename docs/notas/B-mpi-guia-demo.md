# Guía de modificaciones de MPI para la demo (integrante B)

Recetas para los cambios que pueden pedir en la demo. Cada receta: qué piden → dónde → el cambio
mínimo → cómo comprobarlo → la trampa. Todas se probaron el 2026-12-09 sobre `main` (`f23c29e`).

## 0. Antes de tocar nada: diagnosticar

```bash
python tools/gen_dist.py --tipo concentrada --n 20000 --seed 42 -o data/c20k.txt
mpirun -n 4 python mpi/main.py --input data/c20k.txt --steps 3 --partition morton
```

- La salida termina con **la carga por proceso** (partículas e interacciones) y el **desbalance** =
  máximo / promedio de interacciones. Por encima de ~1,1 el reparto está mal.
- La línea `Terminado` da el **proceso más lento por fase**. Si domina `comunicacion`, el LET es
  grande (Morton con cúmulos); si domina `recorrido`, es cálculo.
- Con `htop` abierto: P procesos al 100 %. Si alguno está ocioso, sobra `--oversubscribe` o el
  reparto está mal.
- **Si el programa se cuelga sin mensajes**, es un deadlock: un proceso no llegó a una colectiva. Si un
  proceso lanza una excepción, `Abort` en `main.py` termina a todos y muestra el error.

**Regla de oro (deadlock):** todas las colectivas (`Allreduce`, `Allgatherv`, `Alltoall(v)`,
`gather`, `bcast`, `Barrier`) las llaman **todos** los procesos, **en el mismo orden**. Nunca pongas
una colectiva dentro de `if rank == 0`, ni de un `if` que dependa de datos locales (por ejemplo
`if pos.shape[0] > 0`), ni hagas `return` antes de ella. Un `if` sobre `args` está bien, porque es
igual en todos los procesos.

**Comprobar siempre después del cambio** (100 pasos, el valor por defecto):

```bash
python tools/verify.py --version mpi --n 2000 --workers 4
python tools/verify.py --version mpi --cmd "mpirun --oversubscribe -n 3 python mpi/main.py --partition orb" \
       --workers 3 --n 2000 --tipo dos_cumulos      # P impar y otra partición
```

---

## Parte 1: particionado

Todo el reparto pasa por **`redistribute`** (`mpi/main.py`). Calcula `dest` = proceso de cada
partícula local y después llama a `migrate`, que es igual para cualquier estrategia. **Una
estrategia nueva solo tiene que producir `dest`**; la migración, el LET y el recorrido no cambian.

### 1.1 "Repartan por número de partículas, no por costo" (o al revés: muestren por qué el costo importa)

**Dónde:** `mpi/main.py`, `redistribute`, primera línea del cuerpo.

```python
    cost = np.ones_like(cost)           # reparto ingenuo: todas las partículas pesan lo mismo
    t = time.perf_counter()
    origin, size = global_cube(pos, comm)
```

- Afecta a Morton y a ORB, porque los dos cortan por costo acumulado.
- **Medido** (concentrada, N = 20.000, P = 4): el desbalance sube de **1,008 a 1,071**. Cada proceso
  queda con 5000 partículas, pero las interacciones van de 3,2 M a 3,8 M. Con más P o cúmulos más
  densos, la diferencia crece.
- Otra métrica de costo (por ejemplo, interacciones + 1, o el número de partículas de la hoja): se
  cambia el valor que devuelve `forces`, en `return ..., n_inter.astype(np.float64)`.
- **Trampa:** `cost` tiene que seguir siendo `float64`, porque viaja empaquetado en `migrate`
  (columna 9 de `pack_particles`).

### 1.2 "Agreguen otra estrategia de particionado" (ejemplo: rebanadas en x, *slab*)

Tres cambios. El más fácil de defender es copiar el patrón de ORB.

**a) `mpi/partition.py`**, función nueva (sin MPI, igual que `orb_destinations`):

```python
def slab_destinations(all_pos, all_cost, n_parts, axis=0):
    """--partition slab: rebanadas perpendiculares a un eje, cada una con ~1/n_parts del costo."""
    order = np.argsort(all_pos[:, axis], kind="stable")              # partículas ordenadas por x
    cumulative = np.cumsum(all_cost[order])
    targets = cumulative[-1] * np.arange(1, n_parts) / n_parts
    cuts = np.searchsorted(cumulative, targets, side="right")         # misma regla que Morton y ORB
    dest = np.empty(all_pos.shape[0], dtype=np.int64)
    dest[order] = np.searchsorted(cuts, np.arange(all_pos.shape[0]), side="right")
    return dest
```

La última línea dice que la partícula en la posición `i` del orden va al proceso igual al número de
cortes `≤ i`.

**b) `mpi/main.py`**: agregarla al `import` de `mpi.partition` y a las opciones:
`choices=["morton", "orb", "slab"]` en `parse_args`.

**c) `mpi/main.py`, `redistribute`**, rama `else` (la de ORB; slab necesita las mismas posiciones):

```python
        if partition == "orb":
            all_dest = orb_destinations(all_pos, all_cost, comm.Get_size())
        else:                           # "slab"
            all_dest = slab_destinations(all_pos, all_cost, comm.Get_size())
```

- **Medido:** desbalance 1,020 y `verify` PASA con P = 1, 3 y 4 en dos_cumulos. Hace más
  interacciones que Morton (~4,4 M contra ~3,5 M por proceso): las rebanadas son delgadas y largas,
  así que cortan muchas celdas del octree.
- **Por qué no hay deadlock:** `partition` viene de la línea de comandos y es igual en todos los
  procesos. Todos entran a la misma rama y hacen las mismas colectivas (`Allgatherv` en
  `gather_positions_and_costs` y después `Alltoall` + `Alltoallv` en `migrate`).
- **Trampa:** cada proceso calcula `all_dest` completo (las N partículas) y se queda con su tramo
  `all_dest[offset:offset + n]`. Por eso la función tiene que ser **determinista**: mismo resultado
  en todos los procesos. Con `kind="stable"` lo es; con un desempate al azar, dos procesos podrían
  mandar la misma partícula a sitios distintos.

### 1.3 "Cambien el eje de corte de ORB"

**Dónde:** `mpi/partition.py`, `longest_axis` (marcado `PUNTO DE MODIFICACIÓN`).

Eje de mayor varianza, menos sensible a unas pocas partículas lejanas que estiran la caja:

```python
    return int(np.argmax(pos.var(axis=0)))
```

- **Medido:** desbalance 1,018 y `verify` PASA con P = 3 en dos_cumulos.
- **Alternar x, y, z por nivel:** hay que agregar un parámetro `depth` a `orb_split`, pasar
  `depth + 1` en las dos llamadas recursivas y usar `axis = depth % 3`. Es un cambio de 4 líneas.
- **Para explicar:** el eje solo cambia la forma de las cajas, no el balance, porque el corte sigue
  siendo por costo acumulado. Cajas más cúbicas dan un LET más pequeño (menos `comunicacion`).

---

## Parte 2: LET y criterio de apertura

> **Probado** el 2026-12-10 sobre `main` (`f35799e`), en la máquina de la demo. Cada cambio se aplicó,
> se midió y se deshizo con `git checkout`.

Cómo se usa θ en MPI: el **mismo** valor `--theta` decide dos cosas en dos lugares.
- `accept_cell` (`core_py/traverse.py`): al recorrer, ¿esta celda vale como una masa puntual para
  **esta partícula**? Distancia al centro de masa.
- `can_prune` (`mpi/let.py`): al construir el LET para otro proceso, ¿el receptor aceptaría esta celda
  para **cualquier** partícula de su caja? Misma fórmula, pero con la distancia **mínima** a la caja:
  si se acepta en el punto más cercano, se acepta en todos.

**Invariante:** `can_prune` tiene que ser al menos tan exigente como `accept_cell`. Si poda un nodo que
el receptor habría abierto, ese receptor usa una masa puntual donde debía bajar por el árbol: el
error ya no está acotado por θ, y **el programa no falla, solo da fuerzas peores**.

**La prueba para detectar un LET que poda de más:** comparar el error de las fuerzas contra la suma
directa con P = 1 (no hay LET) y con P = 4. Con el LET bien hecho, el error es el mismo:

```bash
python tools/verify.py --version mpi --workers 1 --n 2000 --tipo concentrada | grep -E "mediana|percentil"
python tools/verify.py --version mpi --workers 4 --n 2000 --tipo concentrada | grep -E "mediana|percentil"
```

- **Medido** (2026-12-10): mediana 1,30e-2 con P = 1 y 1,29e-2 con P = 4; percentil 99: 2,19e-2 y 2,16e-2.
  Con N = 20.000: 1,41e-2 y 1,40e-2. Si el LET podara de más, el error con P = 4 subiría claramente.
- **Ojo, no sirve comparar las fuerzas de P = 1 contra las de P = 4 entre sí:** difieren hasta 5,7e-3
  (mediana 2,1e-4) aunque las dos están bien. Con P = 4, cada proceso construye su árbol **solo con sus
  partículas**: las celdas agrupan partículas distintas que en el árbol global y la aproximación es otra,
  igual de buena. El LET reproduce exactamente el árbol local **del emisor**, no el árbol global de P = 1.

### 2.1 "Cambien θ" o "cambien el criterio de apertura"

**Solo θ:** no se toca código. `--theta` llega a `accept_cell` y a `can_prune` con el mismo valor.

```bash
mpirun -n 4 python mpi/main.py --input data/c20k.txt --steps 3 --theta 0.3
```

- Menor θ: más celdas abiertas, más interacciones, más `recorrido` **y LET más grandes** (más
  `comunicacion`), porque el receptor necesita más detalle de las ramas remotas.
- θ = 0: nunca se poda y cada LET es el árbol local completo del emisor. **Medido** (concentrada
  20k, 3 pasos): P = 1 tarda 20,4 s y P = 4, 6,6 s, con `comunicacion` 0,39 s (contra 0,02 s con
  θ = 0,5). El LET crece, pero el recorrido O(N²) domina y MPI sigue escalando (3,1×).
- θ = 0,3 en el mismo caso: 2,02 s con P = 1 y 0,66 s con P = 4 (`comunicacion` 0,16 s).
- `verify.py --theta 0.3` ajusta solo la tolerancia (crece como θ²).

**Otro criterio** (por ejemplo, distancia al centro geométrico `node_center` en vez del centro de
masa, que es una de las alternativas anotadas en `accept_cell`): **hay que cambiar los dos lugares**.

```python
# core_py/traverse.py, en accel_one: dx, dy, dz se usan también para la FUERZA (pair_accel), así que
# no se tocan; se calcula aparte la distancia al centro geométrico solo para el criterio.
        dx = tree.node_com[node, 0] - x
        dy = tree.node_com[node, 1] - y
        dz = tree.node_com[node, 2] - z
        cx = tree.node_center[node, 0] - x
        cy = tree.node_center[node, 1] - y
        cz = tree.node_center[node, 2] - z
        if accept_cell(tree.node_half[node], cx * cx + cy * cy + cz * cz, theta):   # antes: dx*dx + ...
            fx, fy, fz = pair_accel(dx, dy, dz, tree.node_mass[node], eps2)        # sigue en node_com

# mpi/let.py, can_prune:
d2 = min_dist2_to_box(tree.node_center[node, 0], tree.node_center[node, 1], tree.node_center[node, 2],
                      box_lo, box_hi)       # antes: node_com
```

- La **masa puntual** se sigue poniendo en `node_com`. Lo que cambia es solo la distancia con que se
  decide si se acepta. **Trampa 0:** reemplazar `node_com` por `node_center` en las líneas de `dx`
  también mueve la masa al centro geométrico, y las fuerzas empeoran aunque el criterio quede bien.
- **Trampa:** cambiar solo `accept_cell`. Con P = 1 todo da bien (no hay LET) y `verify.py` con P = 1
  pasa; con P = 4 el LET se poda con el criterio viejo. Por eso siempre hay que comprobar con P > 1 y
  comparar el error de `verify.py` con P = 1 y con P = 4, como arriba.
- **Trampa 2:** `traverse.py` es compartido con `python_mp`: el cambio afecta a las dos versiones de
  Python. OpenMP y CUDA tienen su propia copia (`core_c/traverse.c`, `cuda/traverse_gpu.cuh`).

### 2.2 "Muestren cuánto pesa el LET"

**Dónde:** `mpi/let.py`, `exchange_lets`, justo después del `Alltoall` de los tamaños.

```python
    comm.Alltoall(send_sizes, recv_sizes)
    print(f"rank {rank}: envío {send_sizes[:, 0].sum()} nodos y {send_sizes[:, 1].sum()} partículas, "
          f"recibo {recv_sizes[:, 0].sum()} nodos y {recv_sizes[:, 1].sum()} partículas "
          f"(tengo {src_pos.shape[0]} partículas)", flush=True)
```

- El `print` no comunica: no hay riesgo de deadlock aunque esté en todos los procesos. `flush=True`
  para que no se mezcle el orden de las líneas al final.
- Imprime una vez por cálculo de fuerzas: correr con `--steps 1` (calentamiento, paso 0 y paso 1).
- **Medido** (concentrada 20k, P = 4, último cálculo de fuerzas):

  | partición | partículas propias | partículas recibidas en LET | nodos recibidos |
  |---|---|---|---|
  | Morton | ~5000 por proceso | **~14.300** (rank 2: 4400) | ~21.900 |
  | ORB | ~5000 por proceso | **~2.500** | ~5.200 |

  Con Morton, tres de los cuatro procesos reciben casi **todas** las partículas de los demás (14.300 de
  ~15.000). Explicación probable (no medida): sus dominios son tramos de la curva que se enredan dentro del cúmulo, y casi nada se puede
  podar. Con ORB las cajas son compactas y reciben 6 veces menos. Explica por qué ORB comunica menos.
- Las partículas que viajan son las de **hojas** cercanas: las hojas nunca se podan, solo los nodos
  internos se vuelven pseudo-hojas.

### 2.3 "Hojas con más de una partícula"

**Dónde:** `core_py/tree.py`, `LEAF_SIZE = 1` (es de A, pero lo usa `mpi/`). Ejemplo: `LEAF_SIZE = 8`.

- Árbol con menos nodos: construcción y LET con menos nodos internos. A cambio, cada hoja abierta
  suma directo sobre hasta 8 partículas, así que suben las interacciones por partícula.
- El LET **no poda hojas**: con hojas grandes, las hojas cercanas a la frontera mandan más partículas.
- **Medido** (plummer 200k, P = 4, 3 pasos, alternando los dos valores dos veces):

  | `LEAF_SIZE` | total | recorrido | comunicación | interacciones (rank 0) | error `verify` (mediana) |
  |---|---|---|---|---|---|
  | 1 | 4,7–4,8 s | 4,0 s | 0,84–1,02 s | 79 M | 2,9e-3 |
  | 8 | 5,8–5,9 s | 5,3 s | 0,53–0,59 s | 137 M (+73 %) | 1,7e-3 |

  El LET baja ~40 % (menos nodos internos), pero el recorrido sube más (73 % más interacciones): en
  total, 22 % más lento, con menos error. Una primera corrida suelta había dado lo contrario (8,4 s con
  `LEAF_SIZE = 1`): **siempre repetir y alternar** antes de concluir.
- **Trampa:** también cambia `python_mp`. OpenMP y CUDA no cambian (tienen su propia constante,
  `BH_LEAF_SIZE` en `core_c/common.h`), así que las cuatro versiones dejan de construir el mismo árbol. Para comparar versiones,
  cambiarlo en las dos.
- `verify.py` debe seguir pasando: con hojas más grandes el error baja un poco (más suma directa).

---

## Parte 3: comunicación

> **Probado** el 2026-12-10 sobre `main` (`f35799e`), en la máquina de la demo.

### Todas las llamadas MPI del código

Para responder "¿esta llamada bloquea? ¿cómo se podría trabar?" sin abrir el código:

| Llamada | Dónde | ¿Bloquea? | Cómo se traba |
|---|---|---|---|
| `bcast` (N) | `main` | Sí: los demás esperan al rank 0 | Un proceso no la llama |
| `Allreduce` MIN/MAX | `global_cube` (`partition.py`) | Sí: nadie sale hasta que todos aportan | Un proceso no la llama, o la llama en otro orden |
| `allgather` + 2 `Allgatherv` | `gather_codes_and_costs` (Morton) y `gather_positions_and_costs` (ORB) | Sí | Ídem; además los conteos deben salir del `allgather` |
| `Alltoall` + `Alltoallv` | `migrate` | Sí | Ídem; conteos de recepción adivinados (bug 3) |
| `Allgather` (cajas) | `domain_boxes` (`let.py`) | Sí | Un proceso vacío que hace `return` antes (bug 2) |
| `Alltoall` + `Alltoallv` (LET) | `exchange_lets` | Sí | Ídem `migrate` |
| `Barrier` | `main`, antes de medir | Sí: es solo sincronización | Un proceso no la llama |
| `gather` + `Gatherv` | `gather_rows` (salidas) | La raíz espera a todos; los demás pueden seguir apenas envían | La colectiva dentro de `if rank == 0` (bug 1) |
| `Reduce` MAX | `max_times` | La raíz espera; los demás, en general, siguen | Orden distinto respecto de otra colectiva (bug 5) |
| `gather` (carga) | `report_load` | Ídem `gather` | Ídem |
| `Abort` | `main`, si hay excepción | Termina todos los procesos | — (es la salida de emergencia: sin ella, un proceso con excepción dejaría a los demás colgados) |

**Por qué solo colectivas:** todos los intercambios son "todos con todos" en el mismo punto del
paso. Una colectiva no puede quedar a medio emparejar mientras todos la llamen en el mismo orden, y
MPI elige el algoritmo (árbol, anillo). Con punto a punto hay que emparejar a mano cada envío con su
recepción, y ahí aparecen los bugs 4 y 6.

### 3.1 "Cambien el `Alltoallv` del LET por mensajes punto a punto"

**Dónde:** `mpi/let.py`, `exchange_lets`. Se deja el `Alltoall` de los tamaños (los receptores lo
necesitan para reservar) y se reemplaza solo el `Alltoallv`. Arriba del archivo: `from mpi4py import MPI`.

```python
    send_counts = np.array([b.shape[0] for b in buffers], dtype=np.int64)
    recv_counts = recv_sizes[:, 0] * NODE_COLUMNS + recv_sizes[:, 1] * BODY_COLUMNS
    recv = np.empty(int(recv_counts.sum()))
    offsets = np.concatenate(([0], np.cumsum(recv_counts)))
    requests = []
    for source in range(n_procs):                        # primero se publican TODAS las recepciones
        if recv_counts[source] > 0:
            requests.append(comm.Irecv(recv[offsets[source]:offsets[source + 1]], source=source, tag=7))
    for dest in range(n_procs):                          # después los envíos, cada uno con su búfer
        if send_counts[dest] > 0:
            requests.append(comm.Isend(buffers[dest], dest=dest, tag=7))
    MPI.Request.Waitall(requests)                        # bloquea hasta que terminan todos
    # (el resto de la función, desde "received = []", queda igual)
```

- **¿Bloquea?** `Irecv` e `Isend` no: solo registran la operación y vuelven. `Waitall` sí: espera a
  que terminen todas. Como cada proceso publica todas sus operaciones **antes** de esperar, nadie espera
  algo que el otro todavía no publicó: **no hay deadlock**, sin importar el tamaño de los mensajes.
- **¿Por qué coinciden los envíos con las recepciones?** Porque los dos lados usan los mismos tamaños,
  que vienen del `Alltoall`: si *i* envía algo a *j*, *j* tiene `recv_counts[i] > 0` y publicó su `Irecv`.
- **Trampas:**
  - Un solo búfer reutilizado para todos los `Isend` → bug 6. Aquí cada destino tiene su `buffers[dest]`,
    que vive hasta el `Waitall`.
  - Las vistas `recv[a:b]` de cada `Irecv` no se pueden leer hasta después del `Waitall`.
  - `Send`/`Recv` bloqueantes en lugar de `Isend`/`Irecv` → bug 4 (deadlock con LET grandes).
- **Cuándo conviene:** si casi todos los pares tienen tamaño 0 (cada proceso solo habla con sus vecinos),
  el punto a punto evita tocar a todos. **Medido** (plummer 200k, P = 4, 3 pasos, dos corridas):
  `Alltoallv` 4,60–4,88 s (`comunicacion` 0,76–0,84 s); punto a punto 4,94–5,21 s (0,79–0,85 s). Igual
  dentro del ruido: con P = 4 todos hablan con todos. `verify` PASA con P = 4 y P = 3 (dos_cumulos).
- **Comprobar:** `verify.py` con P = 4 y P = 3, y que el error sea el mismo que con P = 1 (parte 2).

### 3.2 "Separen el tiempo de espera del de comunicación"

La fase `comunicacion` hoy junta tres cosas: construir el LET, transferir datos y **esperar** a que el
proceso más lento llegue a la colectiva (el desbalance). Para separar la espera:

**Dónde:** `mpi/main.py`. Agregar la fase y un `Barrier` al principio de `redistribute`, que es la
primera colectiva del paso (antes, el recorrido y la integración son locales y ahí se acumula la
diferencia entre procesos):

```python
PHASES = ["ordenamiento", "arbol", "recorrido", "integracion", "comunicacion", "espera"]

def redistribute(pos, vel, mass, ids, cost, partition, comm, times):
    t = time.perf_counter()
    comm.Barrier()                                  # el más rápido espera aquí al más lento
    t = add_time(times, "espera", t)
    origin, size = global_cube(pos, comm)           # Allreduce MIN/MAX
    ...
```

- **¿Bloquea?** `Barrier` sí, a todos, hasta que llega el último. Se traba si un proceso no lo llama;
  aquí lo llaman todos porque `redistribute` la llaman todos.
- **Cómo leerlo:** `max_times` toma el máximo de cada fase entre procesos. En `espera`, el máximo es
  la espera del proceso **más rápido**: mide directamente el desbalance. Lo que queda en `comunicacion`
  es construir el LET y transferir.
- **Medido** (concentrada 200k, P = 4, 3 pasos): con reparto por costo, `espera` 0,19 s (desbalance
  1,001); con `cost = 1`, `espera` 0,32 s y `recorrido` del más lento 3,39 s contra 2,93 s (desbalance
  1,065). `comunicacion` queda igual (1,0 s): la diferencia de reparto se ve en `espera`, no ahí.
- **Costo:** un `Barrier` más por paso (microsegundos con P ≤ 16 en una máquina).
- **Trampa:** el CSV de `--timing` gana una fila `espera` y `bench.py` la suma al total. Sirve para la
  demo, pero el contrato común tiene solo las 5 fases: no se sube a `main` sin acordarlo.

### 3.3 "¿Qué pasa con más procesos que partículas, o con un proceso vacío?"

```bash
python tools/gen_dist.py --tipo uniforme --n 5 --seed 1 -o data/n5.txt
mpirun --oversubscribe -n 8 python mpi/main.py --input data/n5.txt --steps 3 --dump-forces /tmp/f.txt
```

- **Medido:** termina en 0,01 s con 3 de los 8 procesos en 0 partículas (desbalance 1,600, lógico con
  5 partículas en 8 procesos). Cada colectiva la siguen llamando todos; los vacíos aportan conteos 0.
- **Dónde está resuelto en el código:**
  - `domain_boxes`: el vacío aporta la caja `lo = +inf`, `hi = -inf` (bug 2 al revés).
  - `exchange_lets`: nadie le envía LET al vacío (`lo > hi`) y el vacío no envía (su árbol no tiene masa).
  - `migrate`, `gather_rows`: los conteos 0 son válidos en las colectivas con `v`.
- **Para explicar:** P > N no tiene sentido para rendimiento, pero muestra que el código no supone "cada
  proceso tiene algo". La distribución de la demo puede dejar un proceso casi vacío con ORB o Morton si
  P es grande.

---

## Parte 4: encontrar el bug con papel y lápiz

En la sustentación dan un fragmento de MPI con un deadlock o una condición de carrera y hay que
encontrarlo leyendo. Estos ejercicios usan **nuestro propio código** con un bug metido a propósito.
Intenta cada uno antes de abrir la respuesta.

**Método en 4 preguntas** (sirve para cualquier fragmento):
1. **¿Qué llamadas comunican?** Márcalas todas: colectivas (`Allreduce`, `Allgather(v)`, `Alltoall(v)`,
   `gather`, `Gatherv`, `Reduce`, `bcast`, `Barrier`) y punto a punto (`Send`, `Recv`, `Isend`, `Irecv`,
   `Wait`).
2. **¿Todos los procesos llegan a cada colectiva, en el mismo orden?** Sigue el camino de un proceso
   cualquiera por cada `if`, `return` y `for`. Un `if` que depende de `rank` o de datos locales es sospechoso.
3. **En punto a punto, ¿cada `Send` tiene su `Recv` y alguien puede avanzar primero?** Si todos
   empiezan con un `Send` bloqueante, nadie llega a su `Recv`.
4. **¿Algún búfer se toca antes de que la comunicación termine?** Con `Isend`/`Irecv`, el búfer es de
   MPI hasta el `Wait`.

**Tres síntomas para reconocer:**
- **Se cuelga sin mensajes y los procesos al 100 % en `htop`:** deadlock. MPI espera activamente
  (*busy-wait*), así que un proceso trabado también consume CPU.
- **Error `MPI_ERR_TRUNCATE` o `message truncated`:** el receptor reservó menos espacio del que llegó.
- **Termina, pero las fuerzas están mal y `verify.py` falla:** carrera de datos o conteos desplazados.

### Bug 1: la salida solo en el rank 0

```python
def write_forces(path, acc, ids, comm):
    if comm.Get_rank() == 0:
        rows = gather_rows(np.column_stack((ids, acc)), comm)   # gather + Gatherv al rank 0
        acc_orig = np.empty((rows.shape[0], 3))
        acc_orig[rows[:, 0].astype(np.int64)] = rows[:, 1:4]
        np.savetxt(path, acc_orig, fmt="%.17g")
```

**Pregunta:** ¿qué pasa con `--dump-forces` y P = 4?

<details>
<summary>Respuesta</summary>

- **Deadlock.** `gather` y `Gatherv` son colectivas: tienen que llamarlas **todos** los procesos. Aquí
  solo las llama el rank 0, que se queda esperando las filas de los ranks 1 a 3 para siempre (`gather`
  bloquea a la raíz hasta que todos aportan).
- Los ranks 1 a 3 siguen de largo y entran a la siguiente colectiva del programa (por ejemplo el
  `Allreduce` de la caja del paso 1). El rank 0 está en otra colectiva distinta: el comportamiento es
  indefinido y en la práctica **se cuelga**.
- **Síntoma:** se cuelga justo después del paso 0, solo cuando se pide `--dump-forces`. Con P = 1
  funciona, porque el rank 0 es el único proceso.
- **Corrección:** la colectiva fuera del `if`; solo escribir el archivo dentro (es lo que hace el código
  real: `gather_rows` se llama siempre y el `if rank == 0` va después).
- **Regla:** dentro de `if rank == 0` puede ir trabajo local (escribir, imprimir), **nunca** comunicación.

</details>

### Bug 2: un proceso sin partículas

```python
def domain_boxes(pos, comm):
    if pos.shape[0] == 0:
        return None                      # "no tengo partículas, no tengo caja"
    mine = np.concatenate((pos.min(axis=0), pos.max(axis=0)))
    boxes = np.empty((comm.Get_size(), 6))
    comm.Allgather(mine, boxes)
    return boxes
```

**Pregunta:** con las 4 distribuciones de `verify.py` y P = 4 funciona. ¿Cuándo falla?

<details>
<summary>Respuesta</summary>

- **Deadlock cuando algún proceso se queda sin partículas.** El `return` está antes del `Allgather`,
  y la condición depende de **datos locales**: el proceso vacío no llama a la colectiva y los demás lo
  esperan para siempre en el `Allgather`.
- **Por qué las pruebas no lo ven:** con el reparto por costo, cada proceso recibe partículas. Pasa con
  P > N (por ejemplo `mpirun -n 8` con 5 partículas) o con una distribución donde un corte deja un
  proceso vacío.
- **Síntoma en nuestro programa** (probado con P = 8 y N = 5): no se cuelga. El proceso vacío falla
  en la línea siguiente de `exchange_lets` (`boxes[dest, :3]` con `boxes = None`:
  `TypeError: 'NoneType' object is not subscriptable`), y el `try/except` con `Abort` de `main.py`
  termina a todos en ~5 s con el error a la vista. Con P = 4 y N = 2000, `verify` PASA: el bug no se ve.
- **Si el proceso vacío no fallara** (por ejemplo, `if src_pos.shape[0] == 0: return []` al principio de
  `exchange_lets`, que se salta las tres colectivas): **se cuelga sin mostrar nada**. Probado: lo cortó
  `timeout` a los 45 s. Es el peor tipo de bug para la demo, porque depende de la distribución.
- **Lección:** el `Abort` de `main.py` convierte muchos deadlocks en errores visibles, pero solo si
  algún proceso lanza una excepción. Un proceso que se salta una colectiva sin fallar no lo activa.
- **Corrección:** el proceso vacío **también** llama al `Allgather` y aporta una caja vacía
  (`lo = +inf`, `hi = -inf`), que es lo que hace el código real. Los demás ven `lo > hi` y no le
  envían LET.
- **Regla:** nunca `return`, `continue` ni `break` antes de una colectiva por una condición que puede
  ser distinta en cada proceso.

</details>

### Bug 3: conteos de recepción calculados a mano

```python
def migrate(pos, vel, mass, ids, cost, dest, comm):
    n_procs = comm.Get_size()
    order = np.argsort(dest, kind="stable")
    send = pack_particles(pos[order], vel[order], mass[order], ids[order], cost[order])
    send_counts = np.bincount(dest, minlength=n_procs).astype(np.int64)
    recv_counts = send_counts.copy()     # "recibo lo mismo que envío"
    recv = np.empty((int(recv_counts.sum()), PACK_COLUMNS))
    comm.Alltoallv([send, send_counts * PACK_COLUMNS], [recv, recv_counts * PACK_COLUMNS])
    return unpack_particles(recv)
```

**Pregunta:** todos los procesos llaman al `Alltoallv`, en el mismo orden. ¿Dónde está el problema?

<details>
<summary>Respuesta</summary>

- **Conteos que no coinciden entre emisor y receptor.** En `Alltoallv`, lo que el proceso *i* envía
  al *j* (`send_counts[j]` en *i*) debe ser exactamente lo que *j* espera recibir de *i*
  (`recv_counts[i]` en *j*). Aquí cada proceso supone que recibe de *j* lo mismo que **él** le manda a
  *j*, y eso casi nunca es cierto: el rank 0 puede mandarle 10 partículas al 1 y recibir 500 del 1.
- **Síntoma:** si llega más de lo reservado, error `MPI_ERR_TRUNCATE` y el programa termina. Si llega
  menos, el estándar lo considera un error igual (los conteos deben coincidir), pero la implementación
  puede terminar sin avisar y dejar el búfer a medio llenar con basura de `np.empty`: partículas
  inventadas, fuerzas absurdas y `verify.py` falla. Con P = 1 funciona (el único conteo es correcto).
- **Corrección:** antes del `Alltoallv`, un `Alltoall` para que cada proceso le diga a cada otro cuánto le
  va a mandar (`comm.Alltoall(send_counts, recv_counts)`). Es lo que hace el código real. Es colectivo y
  bloqueante: cuesta una sincronización más, pero los conteos quedan correctos por construcción.
- **Regla:** en las colectivas con `v`, los conteos de recepción **se comunican**, no se adivinan.

</details>

### Bug 4: el anillo con `Send` y `Recv`

Alguien reemplaza el `Allgather` de las cajas por un anillo de mensajes punto a punto: cada proceso
pasa lo que tiene al siguiente y recibe del anterior, P − 1 veces.

```python
def domain_boxes_ring(mine, comm):
    rank, n_procs = comm.Get_rank(), comm.Get_size()
    right, left = (rank + 1) % n_procs, (rank - 1) % n_procs
    boxes = np.empty((n_procs, 6))
    boxes[rank] = mine
    current = mine.copy()
    incoming = np.empty_like(mine)
    for k in range(1, n_procs):
        comm.Send(current, dest=right, tag=k)
        comm.Recv(incoming, source=left, tag=k)
        boxes[(rank - k) % n_procs] = incoming
        current = incoming.copy()
    return boxes
```

**Pregunta:** con las cajas (6 números) funciona. Si se usa el mismo anillo para pasar los LET
(miles de números), ¿qué pasa?

<details>
<summary>Respuesta</summary>

- **Deadlock con mensajes grandes.** Todos los procesos empiezan con `Send`. `Send` es bloqueante:
  no vuelve hasta que el búfer se puede reutilizar. Con un mensaje pequeño, MPI lo copia a un búfer
  interno y vuelve enseguida (**protocolo eager**). Con uno grande, espera a que el receptor llame a
  su `Recv` (**protocolo rendezvous**). Pero el receptor también está en su `Send`: nadie llega al
  `Recv`, y es una espera circular.
- **Por qué es traicionero:** con las cajas funciona siempre. El mismo código se cuelga cuando el
  mensaje pasa el límite eager, que depende de la implementación y del canal. **Medido en la máquina
  de la demo** (Open MPI, P = 4, memoria compartida): con 3.840 bytes (480 `float64`) termina, con
  4.096 bytes (512 `float64`) se cuelga. El límite son ~4 KB: **las cajas (48 bytes) pasan siempre; un
  LET (miles de nodos × 12 columnas) se cuelga siempre.** Es un bug que **depende del tamaño**: pasa las
  pruebas con datos chicos y se cuelga en la demo. Ver "Reproducir el bug 4" abajo.
- **Correcciones:**
  - `comm.Sendrecv(current, dest=right, recvbuf=incoming, source=left)`: MPI hace el envío y la
    recepción juntos y no puede trabarse.
  - `Isend` + `Recv` + `Wait`: el envío no bloquea, así que cada proceso llega a su `Recv`.
  - Pares/impares: los ranks pares hacen `Send` y después `Recv`; los impares, al revés. Con P impar el
    anillo cierra entre dos procesos del mismo tipo (el último y el rank 0, los dos pares) y hay que
    revisarlo con cuidado: por eso es mejor `Sendrecv`.
  - O no usar el anillo: `Allgather` hace lo mismo en una sola colectiva.
- **Regla:** si todos los procesos hacen la misma secuencia de `Send` bloqueante y después `Recv`, el
  programa es correcto solo por suerte (eager).

</details>

### Bug 5: las mismas colectivas en otro orden

Al final de `main`, alguien quiere que el rank 0 imprima la carga antes que los tiempos:

```python
if comm.Get_rank() == 0:
    report_load(ids, cost, comm)          # gather al rank 0
    slowest = max_times(times, comm)      # Reduce(MAX) al rank 0
else:
    slowest = max_times(times, comm)
    report_load(ids, cost, comm)
```

**Pregunta:** todos los procesos llaman a las dos funciones. ¿Está bien?

<details>
<summary>Respuesta</summary>

- **No: el orden también tiene que ser el mismo.** MPI empareja las colectivas por orden de llamada
  en el comunicador, no por nombre. El rank 0 está en el `gather` y los demás en el `Reduce`: cada uno
  espera una operación que el otro todavía no empezó.
- **Síntoma:** indefinido según el estándar. Lo más común es que se cuelgue; también puede terminar
  con un error o con datos mezclados (el `Reduce` recibe los bytes del `gather`).
- **Corrección:** las colectivas fuera del `if`, en el mismo orden para todos. Si el rank 0 quiere
  imprimir en otro orden, primero se comunican las dos cosas y después decide qué imprime primero:

  ```python
  loads = comm.gather((ids.shape[0], float(cost.sum())), root=0)
  slowest = max_times(times, comm)
  if comm.Get_rank() == 0:
      ...                                 # imprime en el orden que quiera
  ```
- **Regla:** misma lista de colectivas, en el mismo orden, en todos los procesos. Un `if` sobre `rank`
  solo puede cambiar el trabajo **local** entre ellas.

</details>

### Bug 6: el búfer reutilizado con `Isend`

Alguien envía los LET con mensajes no bloqueantes, uno por destino, y reutiliza un solo búfer para
ahorrar memoria:

```python
buffer = np.empty(MAX_LET_SIZE)
requests = []
for dest in range(n_procs):
    if dest == rank:
        continue
    packed = pack_let(*build_let(tree, src_pos, src_mass, boxes[dest, :3], boxes[dest, 3:], theta))
    buffer[:packed.shape[0]] = packed                     # el mismo búfer para todos
    requests.append(comm.Isend(buffer[:packed.shape[0]], dest=dest))
MPI.Request.Waitall(requests)
```

**Pregunta:** no hay deadlock: cada `Isend` vuelve enseguida y el `Waitall` espera a todos. ¿Qué
está mal?

<details>
<summary>Respuesta</summary>

- **Condición de carrera sobre el búfer.** `Isend` solo **empieza** el envío: hasta que su `Wait`
  termina, el búfer le pertenece a MPI, que puede leerlo en cualquier momento. La siguiente vuelta del
  `for` lo sobrescribe con el LET del siguiente destino. Cada destino recibe el LET que le tocaba, el de
  otro proceso o una mezcla, según cuándo MPI leyó la memoria.
- **Síntoma:** termina sin error, pero las fuerzas están mal y **cambian de una corrida a otra**
  (no determinismo, típico de una carrera). Con LET pequeños puede funcionar, porque el protocolo eager
  copia el mensaje dentro del `Isend`: otra vez, pasa las pruebas con N chico.
- **Cómo se detecta:** `verify.py` falla de forma intermitente; correr dos veces con la misma entrada y
  comparar `--dump-forces` muestra diferencias, cosa imposible en un programa correcto.
- **Corrección:** un búfer por destino, que viva hasta el `Waitall` (por ejemplo, una lista
  `buffers.append(packed)` y `comm.Isend(packed, dest=dest)`). O usar `Alltoallv`, que es lo que hace el
  código real: un solo búfer, pero cada destino tiene su propio tramo.
- **Regla:** entre `Isend`/`Irecv` y su `Wait`, el búfer no se escribe (ni se lee, en el caso de
  `Irecv`).

</details>

### Reproducir el bug 4 en vivo

Programa mínimo de 12 líneas (por ejemplo `/tmp/anillo.py`) para mostrar el deadlock y su corrección:

```python
import sys
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, n_procs = comm.Get_rank(), comm.Get_size()
n = int(sys.argv[1])                                      # float64 por mensaje
current = np.full(n, float(rank))
incoming = np.empty(n)
comm.Send(current, dest=(rank + 1) % n_procs, tag=1)      # bloqueante
comm.Recv(incoming, source=(rank - 1) % n_procs, tag=1)
if rank == 0:
    print(f"terminó con {n} float64 ({8 * n} bytes)", flush=True)
```

```bash
timeout 15 mpirun -n 4 python /tmp/anillo.py 480    # 3840 B: termina (eager)
timeout 15 mpirun -n 4 python /tmp/anillo.py 512    # 4096 B: se cuelga, timeout lo corta (código 124)
```

**Corrección:** cambiar las dos líneas de `Send`/`Recv` por una sola:

```python
comm.Sendrecv(current, dest=(rank + 1) % n_procs, sendtag=1,
              recvbuf=incoming, source=(rank - 1) % n_procs, recvtag=1)
```

Probado: con `Sendrecv` termina con 512 `float64` y con 1.048.576 (8 MB).

### Resumen de los 6 bugs

| Bug | Tipo | Síntoma | Regla |
|---|---|---|---|
| 1. Salida solo en el rank 0 | Deadlock (colectiva) | Se cuelga tras el paso 0 con `--dump-forces` | Nada de comunicación dentro de `if rank == 0` |
| 2. Proceso sin partículas | Deadlock (colectiva) | Se cuelga solo con ciertas entradas (en nuestro código, `TypeError` + `Abort`) | Nada de `return` antes de una colectiva por datos locales |
| 3. Conteos adivinados | Conteos cruzados | `MPI_ERR_TRUNCATE` o fuerzas basura | Los conteos de recepción se comunican (`Alltoall`) |
| 4. Anillo `Send`/`Recv` | Deadlock (punto a punto) | Se cuelga con mensajes de más de ~4 KB | `Sendrecv` o `Isend` + `Recv` + `Wait` |
| 5. Colectivas en otro orden | Deadlock (colectiva) | Se cuelga o datos mezclados | Mismas colectivas, mismo orden, en todos |
| 6. Búfer reutilizado con `Isend` | Carrera de datos | Fuerzas mal y distintas en cada corrida | El búfer es de MPI hasta el `Wait` |

**Patrón común:** los bugs 2, 4 y 6 pasan las pruebas con N pequeño o con datos "bonitos". Por eso la
demo usa una distribución desconocida, y por eso se prueba con P impar, con P > núcleos y con
distribuciones extremas, no solo con el caso feliz.
