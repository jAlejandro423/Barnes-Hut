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
- **Síntoma:** se cuelga en el primer cálculo de fuerzas (el del calentamiento), pero solo con ciertas entradas. Es el peor tipo de
  bug para la demo, porque la distribución de la demo es desconocida.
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
  mensaje pasa el límite eager, que depende de la implementación y del canal (unos KB; se mide en la
  receta del final). Es un bug que **depende de N**: pasa las pruebas con N pequeño y se cuelga en la
  demo.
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

### Resumen de los 6 bugs

| Bug | Tipo | Síntoma | Regla |
|---|---|---|---|
| 1. Salida solo en el rank 0 | Deadlock (colectiva) | Se cuelga tras el paso 0 con `--dump-forces` | Nada de comunicación dentro de `if rank == 0` |
| 2. Proceso sin partículas | Deadlock (colectiva) | Se cuelga solo con ciertas entradas | Nada de `return` antes de una colectiva por datos locales |
| 3. Conteos adivinados | Conteos cruzados | `MPI_ERR_TRUNCATE` o fuerzas basura | Los conteos de recepción se comunican (`Alltoall`) |
| 4. Anillo `Send`/`Recv` | Deadlock (punto a punto) | Se cuelga solo con mensajes grandes | `Sendrecv` o `Isend` + `Recv` + `Wait` |
| 5. Colectivas en otro orden | Deadlock (colectiva) | Se cuelga o datos mezclados | Mismas colectivas, mismo orden, en todos |
| 6. Búfer reutilizado con `Isend` | Carrera de datos | Fuerzas mal y distintas en cada corrida | El búfer es de MPI hasta el `Wait` |

**Patrón común:** los bugs 2, 4 y 6 pasan las pruebas con N pequeño o con datos "bonitos". Por eso la
demo usa una distribución desconocida, y por eso se prueba con P impar, con P > núcleos y con
distribuciones extremas, no solo con el caso feliz.
