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
