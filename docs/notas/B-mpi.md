# Ficha del integrante B — núcleo Python (morton, traverse) y versión MPI

Decisiones tomadas, alternativas descartadas y por qué. Lo que está en el `CLAUDE.md` raíz no se repite;
aquí queda el razonamiento para poder defenderlo en la sustentación.

## Máquina de medición

- Intel Core i5-10300H: **4 núcleos físicos, 8 hilos** (2 por núcleo, Hyper-Threading), 1 socket, en WSL2.
  Predicción: hasta P = 4 debería escalar bien; de 4 a 8 la ganancia es mucho menor porque los hilos
  comparten las unidades de cálculo de cada núcleo; con P > 8 (`--oversubscribe`) los procesos se turnan
  el CPU y el tiempo empeora por cambios de contexto y por esperas en las llamadas colectivas.
- Entorno: Python 3.14.4, numpy 2.5.5, numba 0.68.1, mpi4py 4.1.2, matplotlib 3.11.2, Open MPI del sistema.

## Decisiones

### 2026-11-21 — Interfaz del núcleo Python (con A)

Ver la sección "Interfaz del núcleo Python (acordada por A y B)" del `CLAUDE.md` raíz.

1. **El árbol viaja como `namedtuple` `Tree`** con los 9 arreglos `node_*`.
   - Descartado: arreglos sueltos (firmas de más de 12 argumentos, fácil equivocarse de orden en la demo)
     y tupla simple (desempaquetado por posición, mismo riesgo).
   - Verificado (2026-11-21, numba 0.68.1): un `@njit` puede crear y devolver el `Tree`, pasarlo a otra
     función `@njit`, modificar sus arreglos en el lugar y recibir un `Tree` armado en Python (caso LET
     recibido o `shared_memory`). No hace falta el plan B (desempaquetar dentro de las `@njit`).
2. **Caja contenedora en dos funciones** (`local_bounds` y `cube_from_bounds`) para que MPI haga el
   `Allreduce` de `lo`/`hi` entre ambas y todos los procesos usen los mismos códigos de Morton.
3. **Fuentes y objetivos separados en el recorrido** (`src_pos`/`src_mass` y `tgt_pos`): python_mp y MPI
   calculan solo un subconjunto de partículas, y el mismo recorrido sirve para cada LET.
   - La autointeracción no se excluye por índice (fuentes y objetivos son arreglos distintos, y en el LET
     ni siquiera son las mismas partículas). Con ε > 0 su fuerza es 0. Con ε = 0, o ε tan pequeño que
     r²·sqrt(r²) da 0, se salta el par: sin eso Numba lanza ZeroDivisionError y en C sale NaN en silencio.
     Lo detectó A probando `direct_sum.py` con ε = 0 (yo había escrito que el suavizado bastaba siempre).
     A propuso `r2 == 0`; se cambió a `r2·sqrt(r2) == 0` porque con ε = 1e-160 queda ε² = 1e-320 ≠ 0,
     pero r³ sí da 0.
4. **`integrate.py` lo escribe A**: son unas 30 líneas y va junto a la verificación de energía de
   `tools/verify.py`, que es de A. B ya tiene la versión más difícil.
   - Descartado: que lo escriba B porque su paso 1 lo necesita; basta con acordar la firma, y B revisa
     el PR de A.
5. **LET con la misma función de recorrido**: cada envío es un `Tree` independiente; los nodos podados son
   pseudo-hojas (masa y centro de masa, sin partículas). El receptor suma aceleraciones y costos del árbol
   local y de cada LET. Es correcto porque la fuerza total es la suma de las fuerzas de cada árbol.
   - Descartado: función aparte para el LET (dos recorridos que mantener; un cambio de θ en la demo se
     tendría que hacer en dos lugares).
   - Descartado: fusionar el LET con el árbol local (hay que reenlazar índices y `node_next`; frágil).
   - Con θ = 0 el criterio del emisor abre todo, no hay pseudo-hojas y MPI coincide con la suma directa.

### 2026-11-21 — `core_py/morton.py`

1. **Cubo, no caja**: lado = mayor lado de la caja, centrado en ella, con margen relativo `1e-6`.
   El octree necesita celdas cúbicas (`node_half` es un solo número). Sin margen, la partícula del borde
   superior se normalizaría a 2²¹ exacto, que necesita 22 bits.
2. **Intercalado con un bucle de 21 niveles** desde la raíz: `code = (code << 3) | octante`.
   - Descartado: "números mágicos" (máscaras y desplazamientos). Algo más rápido, pero ilegible y no se
     reconstruye de memoria. El bucle tarda ~0,006 s para N = 200.000.
   - Se calcula en `int64` y se guarda en `uint64`: en Numba, `uint64` con `int64` da `float64` y se
     perderían bits.
3. **Convención de bits fija** (`octante = (bit_x << 2) | (bit_y << 1) | bit_z`), escrita en el `CLAUDE.md`
   raíz. Descartado dejarla implícita: si `tree.py` usara otro orden, el árbol saldría mal sin ningún error.
4. **`np.argsort(kind="stable")`** fuera de Numba: reproducible con códigos repetidos. Descartado radix sort
   propio (más código sin ganancia en Python). ~0,018 s para N = 200.000.
5. Riesgo para la demo: con `concentrada` y pocas partículas lejanas, el cubo es enorme, muchas partículas
   comparten código en el nivel 21 y quedan hojas grandes de suma directa (O(k²)). Ver `MAX_DEPTH`.

### 2026-11-25 — `core_py/traverse.py`

1. **Tres funciones pequeñas**: `pair_accel` (fórmula y protección de ε = 0), `accept_cell` (criterio θ,
   `PUNTO DE MODIFICACIÓN`) y `accel_one` (recorrido). Todas las interacciones pasan por `pair_accel`:
   hojas, celdas aceptadas y pseudo-hojas, así que la protección y la fórmula están en un solo lugar.
   - Descartado: todo dentro de `accel_one` (un cambio de θ o de fórmula en la demo quedaría enterrado).
2. **Recorrido con `node_next`, sin pila ni recursión**: hoja o celda aceptada → `node_next`; celda
   rechazada → `node_first_child`. Termina en -1.
   - Descartado: pila explícita (funciona, pero `node_next` ya existe y es lo que porta CUDA) y recursión
     (el enunciado pide recorrido sin recursión; CUDA la evita).
3. **Hojas con partículas siempre por suma directa**, sin probar θ: cubre las hojas grandes de `MAX_DEPTH`.
4. **Costo = interacciones evaluadas** (partículas + celdas) por objetivo; es lo que reparten python_mp y MPI.
5. **`compute_accelerations` sin `parallel=True`**: el paralelismo lo ponen python_mp y MPI con procesos;
   mezclar hilos de Numba con procesos confundiría las mediciones.
6. **Riesgo con θ grande**: con la distancia al centro de masa, si θ ≥ 1/sqrt(3) ≈ 0,58 una celda puede
   aceptarse aunque contenga a la propia partícula (el centro de masa puede estar a una diagonal de ella).
   Con θ = 0,5 no pasa. Alternativas documentadas en `accept_cell`: distancia al centro geométrico, o
   exigir además d > tamaño.
7. Resultados (N = 2.000, contra `direct_sum.py` del PR #3, criterio de `verify.py`):
   - θ = 0: error ~1e-15 en las 4 distribuciones (no 0 exacto: se suma en orden de Morton y la referencia
     en orden de entrada).
   - θ = 0,5: mediana entre 2,8e-3 (plummer) y 1,3e-2 (concentrada, la más cercana al límite 2,5e-2,
     porque la nube densa mide lo mismo que ε).
   - Costo con θ = 0,5 en plummer: mínimo 52, medio 514, máximo 872 interacciones. La partícula más cara
     cuesta 17 veces la más barata: repartir por número de partículas desbalancea.
   - Fuentes partidas en 2 árboles y sumadas (como el LET): misma precisión contra la suma directa
     (mediana 3,3e-3 contra 2,8e-3 con un solo árbol).
   - N = 20.000 uniforme, θ = 0,5: árbol + recorrido en 0,11 s por paso (sin compilación).

### 2026-11-25 — `mpi/main.py`, versión secuencial (P = 1)

1. **El secuencial es el esqueleto de `mpi/main.py`**: el ciclo, el CLI y las salidas son los definitivos;
   el reparto por costo, el LET y `comunicacion` se agregan encima. Se corre sin `mpirun`.
   - Descartado: un archivo secuencial aparte (no está en la estructura, duplicaría código).
2. **Las partículas se reordenan físicamente cada paso con un arreglo `ids`** (índice en el archivo).
   `--dump-forces` usa `acc_orig[ids] = acc`. En MPI las partículas migran y `ids` hace falta igual.
   - Descartado: dejar los arreglos en orden de entrada y ordenar copias (no sirve cuando migran).
   - `sort_particles` reordena pos, vel, mass e ids con la misma permutación: si vel quedara en el orden
     viejo, el kick mezclaría velocidades. Las fuerzas del paso 0 no lo detectarían; la energía sí.
3. **Salidas con `%.17g`**: con `%.6g` falla E0 en `verify.py` (tolerancia 1e-8) aunque el cálculo esté bien.
4. **Tiempos**: suma por fase de todos los pasos; la energía no se mide. El calentamiento de Numba se hace
   con 64 partículas (Numba compila según los tipos, no según el tamaño), así no cuesta un paso completo.
5. Resultados con `verify.py` del PR #3 (N = 2.000, 100 pasos): PASA en uniforme (θ = 0,5 y θ = 0),
   plummer y dos_cumulos. E0 coincide hasta ~1e-14. Deriva de energía en uniforme 3e-4 con θ = 0,5 y
   2,2e-4 con θ = 0: viene del integrador (dt), no del árbol.
6. Tiempos con N = 20.000 uniforme, 20 pasos: recorrido 2,87 s (96 %), ordenamiento 0,07 s, árbol 0,04 s,
   integración 0,01 s. El recorrido es lo que hay que repartir; la fracción secuencial (orden + árbol)
   es ~4 %, lo que limita el speedup teórico (Amdahl) si esa parte no se paraleliza.

### 2026-11-26 — `concentrada` no conserva la energía con los valores por defecto

Con `verify.py` ya fusionado (N = 2.000, 100 pasos): fuerzas bien (mediana 1,3e-2, límite 2,5e-2) y E0
coincide, pero la deriva de energía falla. No es un bug; hay dos causas y se separaron con mediciones:

1. **dt demasiado grande**: la nube densa tiene σ = 1e-3, igual que ε, y colapsa en seguida. Con
   dt = 1e-3 la energía cambia 600 % en el paso 1. Con θ = 0 (suma directa) y dt = 1e-6 se conserva
   (deriva 5,9e-6): el integrador y las fuerzas exactas están bien.
2. **Aproximación del árbol**: con dt = 1e-6 la deriva baja con θ, más o menos como θ²:

   | θ                   | 0,5    | 0,4    | 0,3    | 0,2    | 0      |
   |---------------------|--------|--------|--------|--------|--------|
   | deriva (dt = 1e-6)  | 3,7e-3 | 2,2e-3 | 1,0e-3 | 2,8e-4 | 5,9e-6 |

   Las fuerzas del árbol no salen exactamente de un potencial, y el error pesa más donde la nube densa
   domina la energía (E0 = -182 contra -0,94 en uniforme).

Para la demo con cúmulos densos: bajar `--dt` primero; si además piden conservar la energía, bajar `--theta`
(más precisión a cambio de más interacciones). Afecta a todas las versiones, no solo a MPI.

### 2026-11-28 — Diseño MPI (`--partition morton`) y `mpi/partition.py`

Un paso con P procesos: caja común (`Allreduce`) → cortes de Morton por costo → migración (`Alltoallv`)
→ árbol local con el cubo GLOBAL → LET (`Alltoallv`) → recorrido local + cada LET → kick/drift local.
Todas las llamadas son colectivas: no hay `Send`/`Recv` en pares. El riesgo de deadlock es que un proceso
se salte una colectiva (un `return` si está vacío, un `if rank == 0` alrededor de un `Allreduce`), así
que todo soporta procesos sin partículas.

1. **Inicio**: el rank 0 lee el archivo y hace `Scatterv` por bloques con costo = 1; el primer paso ya
   reparte por Morton. Descartado: que todos lean el archivo (P lecturas repetidas).
2. **Cortes**: `Allgatherv` de códigos y costos de todas las partículas; cada proceso calcula los mismos
   cortes (sin `Bcast`). Corte k = código de la primera partícula cuyo costo acumulado pasa k·total/P.
   - Códigos y costos van en dos `Allgatherv`: un código de 63 bits no cabe exacto en float64 (53 bits).
   - Descartado: `Gatherv` al rank 0 + `Bcast` (dos llamadas, los demás esperan igual).
   - Descartado: histograma de costo por celdas gruesas con `Allreduce`: en `concentrada` el 90 % cae en
     una celda y no se puede cortar dentro de ella.
   - Riesgo conocido: partículas con el mismo código (misma celda de 1/2²¹) van siempre al mismo proceso;
     si el corte cae dentro de ese grupo, el grupo entero se va a un lado y un proceso puede quedar vacío.
3. **Migración**: `Alltoall` de conteos (el receptor necesita saber cuánto reservar) y un solo `Alltoallv`
   con las partículas en `float64[n, 9]` (pos, vel, mass, id, cost; id exacto hasta 2⁵³).
   Descartado: un `Alltoallv` por arreglo (5 llamadas que deben ir en el mismo orden en todos).
4. **Caja común**: `Allreduce` MIN/MAX; un proceso vacío aporta lo = +inf, hi = -inf (`local_bounds`
   falla con un arreglo vacío).
5. Pruebas (`mpirun -n 1, 2, 4`, N = 10.000, costos al azar, un proceso empieza vacío): no se pierde ni
   duplica ninguna partícula, cada proceso queda en su tramo, los datos llegan intactos, costo por proceso
   con < 0,1 % de diferencia (las partículas varían 3 %). Los cortes coinciden en todos los procesos con
   el cálculo centralizado; el cubo coincide con el secuencial.

### 2026-11-29 — `mpi/let.py` y la integración en `mpi/main.py`

1. **Poda del LET** (`can_prune`, `PUNTO DE MODIFICACIÓN`): un nodo interno se vuelve pseudo-hoja solo si
   θ lo acepta a la **distancia mínima** a la caja de las partículas del receptor (si se acepta en el
   punto más cercano, se acepta en todos). Las hojas nunca se podan y viajan con sus partículas.
   Los nodos abiertos viajan como internos con masa y centro de masa: el receptor les aplica su criterio
   con la distancia real. Por eso el LET da **bit a bit** las mismas aceleraciones que el árbol completo
   del emisor (probado en las 4 distribuciones, θ = 0,5 y 0, P = 1, 2, 4 y con un proceso vacío).
   - Descartado: distancia al centro de la caja remota (podría podar un nodo que una partícula del borde
     necesitaba abierto; el error ya no estaría acotado por θ).
   - Construcción por niveles, como `build_tree`: al abrir un nodo se agregan todos sus hijos seguidos.
2. **Intercambio**: `Allgather` de cajas (un proceso vacío aporta +inf/-inf y no recibe LET), `Alltoall`
   de (nodos, partículas) por destino y un `Alltoallv` de un búfer float64 por destino (nodos [M, 12] y
   partículas [K, 4]; enteros exactos en float64). `node_next` no viaja: el receptor llama a `link_next`.
3. **Problema conocido: la caja de un tramo de Morton es muy grande.** Un tramo no es compacto en el
   espacio: un pedazo de la nube densa y unas partículas sueltas lejos dan una caja de hasta el 75 % del
   cubo. N = 20.000, P = 4, θ = 0,5, fracción de partículas remotas que viaja en el LET: uniforme 31 %,
   dos_cumulos 32 %, plummer 60 %, concentrada 85 %. Mejora posible: describir cada proceso con varias
   cajas (las de los nodos de su árbol con pocas partículas) y podar contra la más cercana.
   Se dejó para después de tener la versión completa y medir `comunicacion`.
4. **Reparto inicial = migración desde el rank 0** (cambió la decisión 1, que decía `Scatterv` por
   bloques): el rank 0 lee el archivo, los demás empiezan vacíos y se llama a la misma `redistribute` de
   cada paso con costo 1. Una función menos, y desde el primer paso el reparto ya es por Morton.
5. **Salidas**: `gather` de conteos + `Gatherv` al rank 0 para `--dump-forces` (filas id, ax, ay, az;
   `acc_orig[id] = acc`) y `--energy-log` (U necesita todas las posiciones). `--timing` con `Reduce(MAX)`:
   el proceso más lento decide cuánto dura el paso. Al final se imprime la carga por proceso.
6. **Fases**: `gather_codes_and_costs`, `migrate` y `exchange_lets` cuentan como `comunicacion` (esta
   última incluye construir los LET); `splitters_from_costs` (argsort de N) cuenta como `ordenamiento`.
   Ojo al interpretar: el tiempo de espera dentro de una colectiva (por desbalance) también cae en
   `comunicacion`.
7. **Resultados**:
   - `verify.py --workers 1, 2, 4` PASA en uniforme (θ = 0,5 y 0), plummer y dos_cumulos. Mismos errores
     que el secuencial (con P = 4: uniforme 3,8e-3, plummer 2,9e-3); deriva de energía igual (3,1e-4 en
     uniforme).
   - Reparto por costo, N = 4.000, P = 4: desbalance (máximo / promedio) en concentrada 1,24 con costo 1
     (por número de partículas) y 1,00 con el costo medido, aunque las partículas por proceso van de 784
     a 1.136.
   - Tiempos N = 20.000, 10 pasos (proceso más lento):

     | P | uniforme total | recorrido | comunicacion | concentrada total | recorrido | comunicacion |
     |---|----------------|-----------|--------------|-------------------|-----------|--------------|
     | 1 | 1,08 s         | 1,00 s    | 0,05 s       | 1,67 s            | 1,58 s    | 0,04 s       |
     | 2 | 0,61 s         | 0,53 s    | 0,06 s       | 0,89 s            | 0,75 s    | 0,11 s       |
     | 4 | 0,48 s         | 0,34 s    | 0,16 s       | 0,72 s            | 0,49 s    | 0,25 s       |
     | 8 | 0,51 s         | 0,27 s    | 0,25 s       | 0,70 s            | 0,42 s    | 0,30 s       |

     Speedup en uniforme: 1,8 con P = 2, 2,3 con P = 4, 2,1 con P = 8. El recorrido no baja a la cuarta
     parte con P = 4 porque recorrer P árboles separados cuesta más interacciones que un solo árbol
     global. La comunicación crece con P (más LET y el `Allgatherv` de N códigos) y con P = 8 ya pesa
     tanto como el recorrido. Con P = 8 además se usan los hilos de Hyper-Threading.

### 2026-11-30 — `--partition orb` y dos arreglos de la revisión

1. **ORB con el mismo patrón que Morton**: `Allgatherv` de posiciones y costos, cada proceso calcula la
   misma bisección y toma el destino de sus partículas de su tramo (los datos llegan en orden de rank);
   después, la misma `migrate`. Solo cambia la rama de `redistribute` (`PUNTO DE MODIFICACIÓN`).
   - Descartado: buscar la mediana en paralelo con `Allreduce` iterativos (más código, difícil de
     cambiar en la demo).
   - `orb_split` es recursiva: profundidad log₂P y se lee como "bisección recursiva". El enunciado
     prohíbe la recursión solo en el recorrido del árbol.
   - Eje de corte = lado más largo de la caja del grupo (`longest_axis`, `PUNTO DE MODIFICACIÓN`).
     Alternativas: alternar x, y, z, o el eje de mayor varianza.
   - P impar: la primera mitad recibe P//2 procesos y su fracción del costo (1/3 con P = 3).
2. **Resultados** (`verify.py --cmd "mpirun -n P python mpi/main.py --partition orb"`): PASA con
   P = 1, 2, 3, 4 en uniforme (θ = 0,5 y 0), plummer y dos_cumulos. El error cambia un poco con P (plummer
   2,8e-3 con P = 1 y 4,0e-3 con P = 2), porque cada proceso aproxima con su propio árbol. Desbalance de
   costo 1,000 con P = 2 a 8 y cajas sin superposición.
3. **Morton contra ORB: no hay un ganador absoluto.**
   - Fracción de partículas remotas que viaja en el LET (N = 20.000, θ = 0,5):

     | Distribución | ORB P = 4 | Morton P = 4 | ORB P = 8 | Morton P = 8 |
     |--------------|-----------|--------------|-----------|--------------|
     | uniforme     | 14 %      | 34 %         | 10 %      | 29 %         |
     | plummer      | 25 %      | 60 %         | 19 %      | 48 %         |
     | dos_cumulos  | 15 %      | 43 %         | 15 %      | 35 %         |
     | concentrada  | 23 %      | 83 %         | 17 %      | 61 %         |

   - Interacciones totales en concentrada: P = 1: 14,10 M; P = 4: Morton 14,16 M, ORB 15,50 M (+10 %);
     P = 8: Morton 14,23 M, ORB 17,11 M (+21 %).
   - Tiempos con P = 8, N = 20.000, 10 pasos (proceso más lento):

     | Caso                | Total  | Ordenamiento | Recorrido | Comunicación |
     |---------------------|--------|--------------|-----------|--------------|
     | uniforme Morton     | 0,58 s | 0,02 s       | 0,27 s    | 0,30 s       |
     | uniforme ORB        | 0,57 s | 0,17 s       | 0,29 s    | 0,11 s       |
     | concentrada Morton  | 0,83 s | 0,03 s       | 0,45 s    | 0,44 s       |
     | concentrada ORB     | 0,89 s | 0,18 s       | 0,49 s    | 0,25 s       |

   - Por qué: ORB da cajas compactas, así que el LET es ~3 veces más pequeño y se comunica menos. Pero sus
     planos atraviesan celdas del octree: una celda partida entre dos procesos queda como dos pedazos en
     dos árboles y ninguno se acepta como bloque, así que hay más interacciones. Los tramos de Morton son
     casi siempre uniones de celdas completas (+1 %). Además ORB es secuencial y se repite en cada proceso
     (log₂P `argsort` de N). En una sola máquina el `Alltoallv` es barato y Morton empata o gana; con P
     grande o una red lenta, ORB ganaría.
4. **Arreglo (observación de C en el PR #7)**: un proceso sin partículas ya no envía LET. Su árbol es una
   raíz sin masa que el receptor contaba como una interacción más. Con N = 5 y P = 8 (3 procesos vacíos)
   cada partícula contaba 8 interacciones en vez de 5.
5. **Arreglo: una excepción en un proceso colgaba el programa.** Con un archivo de entrada vacío, el rank 0
   lanzaba `IndexError` y terminaba, y el rank 1 se quedaba esperando para siempre en el `bcast` de N.
   Es un deadlock: una colectiva que un proceso nunca alcanza. Ahora `main()` va dentro de un `try` que
   imprime el error y llama a `MPI.COMM_WORLD.Abort(1)`, que termina a todos. Importa en la demo: un error
   en una modificación hecha en vivo se ve en vez de colgarse sin mostrar nada.
   - Descartado: lanzar con `python -m mpi4py` (hace lo mismo, pero hay que acordarse de escribirlo y
     habría que cambiar `verify.py`, que es de A).

### 2026-12-07 — Prueba con N = 200.000 y tope de energía

1. **N = 200.000 funciona** con las dos particiones y P = 1, 4 y 8 (3 pasos, proceso más lento):

   | Caso                 | Total  | Ordenamiento | Recorrido | Comunicación | Memoria máx. por proceso |
   |----------------------|--------|--------------|-----------|--------------|--------------------------|
   | uniforme P=1         | 6,01 s | 0,11 s       | 5,61 s    | 0,20 s       | 283 MB                   |
   | uniforme P=4 Morton  | 2,46 s | 0,08 s       | 2,05 s    | 0,39 s       | 279 MB                   |
   | uniforme P=4 ORB     | 2,54 s | 0,42 s       | 1,79 s    | 0,36 s       | 255 MB                   |
   | uniforme P=8 Morton  | 2,24 s | 0,15 s       | 1,25 s    | 0,90 s       | 273 MB                   |
   | uniforme P=8 ORB     | 3,20 s | 1,03 s       | 1,61 s    | 0,76 s       | 247 MB                   |
   | concentrada P=1      | 11,65 s| 0,17 s       | 11,14 s   | 0,23 s       | 284 MB                   |
   | concentrada P=4 Morton | 5,18 s | 0,13 s     | 3,86 s    | 1,35 s       | 348 MB                   |
   | concentrada P=4 ORB  | 4,98 s | 0,45 s       | 4,08 s    | 0,50 s       | 256 MB                   |
   | concentrada P=8 Morton | 5,43 s | 0,22 s     | 3,30 s    | 2,92 s       | 322 MB                   |
   | concentrada P=8 ORB  | 4,55 s | 0,91 s       | 3,12 s    | 0,63 s       | 247 MB                   |

   - Desbalance de costo ≤ 1,011 en todos los casos.
   - Un paso con P = 1 tarda ~2 s en uniforme y ~3,9 s en concentrada: 100 pasos son 3 a 7 minutos.
   - **Con N grande, ORB gana en concentrada** (P = 8: 4,55 s contra 5,43 s). La comunicación de Morton
     crece con el LET (2,92 s con P = 8) y pasa a dominar; con N = 20.000 empataban. En uniforme, Morton
     sigue ganando con P = 8 porque el cálculo secuencial de ORB (1,03 s) crece con N.
   - La memoria por proceso casi no baja con P: cada proceso junta los N códigos (o posiciones) para
     calcular los cortes, y Numba y Python ocupan ~200 MB fijos.
2. **Tope de energía** `MAX_N_ENERGY = 5000` (`PUNTO DE MODIFICACIÓN`), igual que `BH_MAX_N_ENERGY` en
   OpenMP: con N mayor se avisa y no se escribe el CSV (U es O(N²); con N = 200.000 no terminaría). La
   condición usa N, que todos recibieron en el `bcast`, así que todos los procesos dejan de llamar a las
   colectivas de la energía a la vez. Descartado: escribir U = 0 o solo K (rompe el contrato step,K,U,E).

## Mediciones con `bench.py` (2026-12-10)

Comando (uno por distribución, Morton y ORB alternadas en cada repetición):
`python tools/bench.py --version mpi --variant "--partition morton" --variant "--partition orb"
--procs 1 2 4 8 16 --n 20000 200000 --tipo <plummer|concentrada>` (10 pasos, 3 repeticiones, mediana).
Datos: `results/bench_mpi_plummer.csv` y `results/bench_mpi_concentrada.csv`. Máquina: la de arriba.

1. **Speedup con N = 200.000** (T(1) en segundos, 10 pasos):

   | P  | plummer Morton | plummer ORB | concentrada Morton | concentrada ORB |
   |----|----------------|-------------|--------------------|-----------------|
   | 1  | 34,7 s         | 34,4 s      | 24,6 s             | 24,0 s          |
   | 2  | 1,79×          | 1,61×       | 1,72×              | 1,61×           |
   | 4  | **2,46×**      | 2,01×       | **2,20×**          | 2,09×           |
   | 8  | 2,40×          | 1,91×       | 2,00×              | 1,18× (ruido)   |
   | 16 | 1,72×          | 1,04×       | 1,41×              | 0,89×           |

   Con N = 20.000 el patrón es el mismo con speedups menores (Morton plummer: 1,88× / 2,69× / 2,60× /
   1,24×). ORB concentrada P = 8 no es confiable: las 3 repeticiones dieron 13,0 / 20,4 / 27,1 s.
2. **Desglose, plummer 200k, Morton** (proceso más lento por fase, segundos en 10 pasos):

   | P  | recorrido | comunicación | ordenamiento | total |
   |----|-----------|--------------|--------------|-------|
   | 1  | 33,6      | 0,6          | 0,3          | 34,7  |
   | 4  | 11,2      | 2,4          | 0,3          | 14,1  |
   | 8  | 9,4       | 4,6          | 0,5          | 14,4  |
   | 16 | 8,3       | 11,6         | 0,3          | 20,2  |

3. **Lectura:**
   - **El óptimo es P = 4 = núcleos físicos.** De 4 a 8 el recorrido baja solo 16 % (los hilos de
     Hyper-Threading comparten las unidades de cálculo) y la comunicación se duplica: el total no mejora.
     Se cumplió la predicción de la sección "Máquina de medición".
   - **Con P = 16 (más procesos que hilos) empeora.** `comunicacion` llega a 11,6 s porque esa fase
     incluye construir el LET **y la espera en las colectivas**: un proceso desalojado por el sistema
     operativo llega tarde al `Alltoallv` y todos lo esperan.
   - **Morton gana a ORB con P ≥ 2**, sin desbalance en ninguno de los dos (≤ 1,004 con P = 4). ORB hace
     más interacciones: con P = 4, 92,3 M contra 79,0 M por proceso en plummer (+17 %) y 46,5 M contra
     40,6 M en concentrada (+15 %). Con Morton, la suma de los 4 (316 M) es casi la de P = 1 (315,6 M).
     Hipótesis, **no medida**: los dominios de Morton son celdas enteras del octree; los cortes de ORB
     parten celdas, y cada pedazo llega en un LET distinto y se evalúa aparte.
   - **ORB tiene trabajo redundante:** cada proceso junta las N posiciones y calcula la bisección
     completa, así que `ordenamiento` crece con P (plummer: 0,2 s con P = 1, 5,1 s con P = 16).
     Es la fracción secuencial que aplana su curva antes que la de Morton.
   - **ORB comunica menos** (plummer P = 4: 1,6 contra 2,4 s; A midió 2,1 contra 4,3 s en dos_cumulos),
     pero no compensa el recorrido extra.
   - **Corrige la conclusión del 2026-12-07** ("con N grande, ORB gana en concentrada"): era una sola
     corrida de 3 pasos. Con 10 pasos y 3 repeticiones, en concentrada P = 4 quedan casi empatados
     (11,2 contra 11,5 s); con P = 8 la mediana favorece a Morton (12,3 contra 20,4 s), pero ORB es muy ruidoso.

## Decisiones pendientes (proponer antes de programar)

- Mejora del LET con varias cajas por proceso: menos urgente, ORB ya reduce el LET de concentrada del
  83 % al 23 %. Decidir con las mediciones si vale la pena para Morton.
