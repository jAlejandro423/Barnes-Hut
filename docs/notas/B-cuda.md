# Ficha del integrante B — versión CUDA (recorrido y main)

Decisiones de mi parte de CUDA, alternativas descartadas y por qué. C es el dueño principal de CUDA y
anota las suyas en `C-cuda.md` (construcción del árbol en GPU); aquí va lo mío y lo que acordamos.

## Reparto con C (2026-12-09)

- **C:** `cuda/tree_gpu.cuh`, con códigos de Morton, ordenamiento, construcción del árbol, masa y centro
  de masa en GPU. Prueba: los 9 arreglos `node_*` salen iguales a los de `core_c` con la misma entrada.
- **B:** `cuda/device_tree.cuh` (interfaz), `cuda/traverse_gpu.cuh` (kernel de recorrido) y
  `cuda/barnes_hut.cu` (CLI común, E/S, KDK, tiempos con `cudaEvent`), más el notebook, la integración
  con `verify.py`/`bench.py` y `compute-sanitizer` del programa completo.
- **Por qué así:** `traverse.py` es mío y el recorrido con `node_next` es casi una traducción. Además,
  las modificaciones de CUDA que piden en la demo (asignar partículas a warps, θ) están en el recorrido.
  A había propuesto la división núcleo/alrededor; la mantenemos con el recorrido de mi lado.
- **Sin bloqueos:** al principio mi recorrido usa el árbol que construye `core_c` en CPU, copiado a la
  GPU (son los mismos arreglos). Cuando esté la construcción de C, solo se reemplaza esa llamada.
  Cada uno escribe archivos distintos: no hay conflictos de merge.
- Ramas: `feat/cuda-recorrido` (B) y `feat/cuda-arbol` (C). Revisión: C revisa a B y A revisa a C.

## Entorno local (2026-12-09)

- **GPU: GeForce GTX 1650 (4 GB), Turing, sm_75**, la misma arquitectura que la T4 de Colab, con FP64 a
  1/32 de FP32 en las dos. Lo que se compila y prueba aquí se comporta igual allá. Cambian el número de
  núcleos y la memoria (T4: 40 SM y 16 GB; 1650: 14 SM y 4 GB).
- **CUDA Toolkit 13.1** de los repositorios de Ubuntu 26.04: solo `cuda-nvcc-13-1`,
  `cuda-sanitizer-13-1` y `cuda-cudart-dev-13-1`, que incluyen CCCL (Thrust/CUB). En WSL **no se
  instala driver de Linux**: el driver es el de Windows.
  - Descartado: el toolkit completo (109 paquetes, documentación y librerías que no usamos) y el
    repositorio de NVIDIA (no hace falta en 26.04).
  - Descartado: trabajar solo en Colab, porque cada prueba exige subir archivos y esperar la sesión.
    Colab queda para la corrida final del notebook y las mediciones con N grande.
- Se compila con `-arch=sm_75`, que sirve para las dos GPU.
- `compute-sanitizer` en WSL necesita, en Windows y como administrador,
  `reg add "HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger" /v EnableInterface /t REG_DWORD /d 1 /f`
  y después `wsl --shutdown`. Probado: 0 errores en un programa correcto, y detecta una escritura fuera
  de rango con archivo y línea si se compila con `-lineinfo`.
- **TDR de Windows:** un kernel que dura más de 2 s lo mata el sistema operativo. Con FP64 y N = 200.000
  en la 1650 (y mucho más con `compute-sanitizer`), el recorrido puede pasar ese límite. Por eso, en
  local se prueba con N pequeño (2.000 a 5.000, lo que usa `verify.py`) y se mide N grande en Colab,
  que no tiene ese límite. **Medido el 2026-12-10: en este portátil no se aplica mientras la 1650 no
  maneje una pantalla** (ver la sección siguiente).

## TDR medido en la GTX 1650, para la demo (2026-12-10)

La demo es en este portátil, la única GPU del grupo. Pregunta: ¿hasta qué θ y N aguanta `cuda/bh` antes
de que Windows mate el kernel (TDR, 2 s)?

- `TdrDelay` no está en el registro (`HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`): rige el
  valor por defecto de Windows, 2 s.
- Recorrido por paso (`cuda/bh --arbol cpu`, diferencia entre `--steps 3` y `--steps 1`, dividida entre 2;
  incluye las copias):

  | caso | interacciones por partícula | recorrido por paso |
  |---|---|---|
  | plummer 200k, θ = 0,5 | 1.578 | 0,39 s |
  | plummer 200k, θ = 0,3 | 5.523 | 1,57 s |
  | plummer 200k, θ = 0,2 | 14.449 | **4,68 s** |
  | concentrada 200k, θ = 0,5 | 1.190 | 0,33 s |
  | concentrada 200k, θ = 0,2 | 9.251 | **2,93 s** |
  | uniforme 20k, θ = 0 | 20.000 | 0,32 s |
  | uniforme 50k, θ = 0 | 50.000 | 1,85 s |

- **Los dos casos de más de 2 s terminaron bien**, sin corte ni reinicio del driver. Causa probable:
  `nvidia-smi` da `Display Active: Disabled`; el portátil tiene gráficos híbridos, la pantalla la maneja
  la GPU integrada y la 1650 solo calcula. Windows no vigila igual a una GPU que no dibuja la pantalla.
- **Riesgo para la demo:** en muchos portátiles el HDMI sale directo de la GPU NVIDIA. Con un proyector
  conectado, la 1650 pasaría a manejar una pantalla y el límite de 2 s podría aplicarse. **Sin probar
  todavía:** conectar un monitor por HDMI, mirar si `Display Active` cambia a `Enabled` y repetir plummer
  200k con θ = 0,2.
- **Regla segura si se proyecta por HDMI:** con N = 200.000, θ ≥ 0,3 (1,6 s por paso); con θ = 0 (suma
  directa), N ≤ 50.000. Si piden algo más exigente, bajar N. El tiempo crece con las interacciones
  (θ = 0,2 cuesta ~9 veces lo de θ = 0,5 en plummer), así que se estima con la columna de interacciones.

## Decisiones

### 2026-12-09 — `cuda/device_tree.cuh`: interfaz entre construcción y recorrido

1. **`DeviceTree` = los mismos 9 campos que `Tree` de `core_c`**, mismos nombres y tipos (`Vec3*`,
   `double*`, `int64_t*`), con punteros a memoria de la GPU, más `n_nodes`. Quedan fuera `capacity` y
   `node_level`, internos de la construcción en CPU.
2. **Se pasa por valor a los kernels:** son 80 bytes de punteros que van a la memoria de parámetros
   una vez por lanzamiento. Los datos no se copian.
3. **Se mantienen `Vec3` (arreglo de structs) e `int64_t`, como en `core_c`.** El port queda casi
   literal y la construcción de C en GPU llena exactamente la misma struct. Leer los nodos así no
   cuesta mucho: con las partículas en orden de Morton, los hilos de un warp visitan casi los mismos
   nodos a la vez, y la GPU sirve una misma dirección a todo el warp en una sola lectura.
   - Descartado por ahora: separar x, y, z en tres arreglos (más ordenado para la memoria, pero aleja
     el port de `core_c`). Se reconsidera si las mediciones lo justifican.
4. **Memoria explícita (`cudaMalloc` + `cudaMemcpy`).**
   - Descartado: memoria unificada (`cudaMallocManaged`). Es más simple, pero oculta las copias, y el
     enunciado pide tiempos por fase.
5. **`CUDA_CHECK` en cada llamada a la API**, y `CUDA_CHECK(cudaGetLastError())` después de cada
   kernel: los errores de CUDA no se ven si no se consultan. Se probó provocando un error a propósito.
6. **`extern "C"` alrededor de los includes de `core_c`:** `nvcc` compila los `.cu` como C++, que cambia
   los nombres de las funciones al enlazar. Sin esto no encontraría las funciones compiladas como C.

7. **`copy_to_device<T>` como plantilla:** una sola función (`cudaMalloc` + `cudaMemcpy`) para `Vec3`,
   `double` e `int64_t`, en vez de 18 líneas casi iguales donde es fácil equivocarse de tamaño.
   `cudaMemcpy` es síncrona: al regresar, los datos ya están en la GPU.
8. **`tree_to_device` copia solo los `n` nodos usados, no `capacity`** (`core_c` reserva `2n + 64`).
9. **`tree_free_device` deja la struct en cero** (punteros `NULL`): como `cudaFree(NULL)` no hace nada,
   liberar dos veces por error no rompe el programa.
10. Las funciones del `.cuh` son `static`: el encabezado se puede incluir en varios archivos sin que el
    enlazador encuentre dos definiciones.

**Comprobado** (plummer, N = 5000, 7428 nodos, árbol de `core_c` en CPU): los 9 arreglos son idénticos
byte a byte tras copiarlos a la GPU y traerlos de vuelta. Un kernel lee la masa de la raíz (1) y la suma
de las hojas (0,999999999999923; la diferencia es el orden de la suma en punto flotante, no un error).
`tree_free_device` dos veces no falla. `compute-sanitizer --leak-check full` da 0 errores.

### 2026-12-09 — `cuda/traverse_gpu.cuh`: kernel de recorrido

1. **Un hilo por partícula, en orden de Morton.** Los 32 hilos de un warp son vecinas en el espacio:
   recorren casi los mismos nodos y toman casi las mismas decisiones, y eso da poca divergencia.
   La asignación hilo → partícula está en `particle_of_thread` (`PUNTO DE MODIFICACIÓN`; identidad por
   defecto, con la variante intercalada en el comentario para la demo).
   - Descartado: recorrido cooperativo por warp (pila compartida, los 32 hilos deciden juntos). Elimina
     la divergencia, pero es mucho más difícil de explicar y modificar en la demo.
   - Descartado por ahora: los primeros niveles del árbol en memoria compartida (optimización si las
     mediciones muestran que la memoria es el cuello de botella).
2. **Sin recursión, con `node_next`:** el mismo `while (node != -1)` de `bh_accel_one`. Sin pila, sin
   memoria compartida y sin `__syncthreads()`: los hilos no comparten nada.
3. **Sin condición de carrera:** cada hilo escribe solo `acc[i]` y `cost[i]` de su partícula. El
   `if (t >= n) return` evita que los hilos sobrantes del último bloque escriban fuera del arreglo.
4. **FP64**, como `core_c`. En la T4 y la 1650, FP64 es 1/32 de FP32, pero con FP32 no se cumple la
   tolerancia de energía de `verify.py`.
5. **`BLOCK_SIZE = 128`** (`PUNTO DE MODIFICACIÓN`, múltiplo de 32). El kernel usa 62 registros por
   hilo (`-Xptxas -v`): en Turing caben 1024 hilos por SM, así que hay ocupación completa.
6. **FMA activada (la opción por defecto de `nvcc`).** Con FMA, `a·b + c` es una sola instrucción con un
   redondeo; la CPU redondea dos veces. Por eso solo ~10 % de las aceleraciones son idénticas bit a
   bit, con un error relativo ≤ 3,2e-15. Con `--fmad=false` coinciden el 100 % bit a bit: eso prueba
   que el port es exacto. Se deja FMA (más rápida y más precisa); `--fmad=false` queda para probar.

**Comprobado** contra `bh_compute_accelerations` de `core_c`, con el mismo árbol (uniforme, plummer y
concentrada con N = 5000; dos_cumulos con N = 3001; θ = 0,5 y 0): costo igual en el 100 % de las
partículas (la GPU recorre exactamente los mismos nodos). `compute-sanitizer`: memcheck con
`--leak-check full`, racecheck e initcheck, todos con 0 errores.

### 2026-12-09 — `cuda/barnes_hut.cu` y `cuda/Makefile` (etapa 1: la CPU dirige)

1. **Dos etapas.** Etapa 1 (esta): las partículas viven en la CPU. En cada paso, `core_c` ordena y
   construye el árbol, se copian el árbol, `pos` y `mass` a la GPU, el kernel calcula las aceleraciones,
   se traen `acc` y `cost`, y el KDK se hace en la CPU. Etapa 2 (con el árbol de C): todo en la GPU y
   las partículas no salen de ella entre pasos.
   - Descartado hacer ya la etapa 2: con el árbol en CPU habría que traer `pos` en cada paso de todos modos.
2. **Funciones del host adaptadas de `c_omp/main.c`** (CLI con `getopt_long`, permutación y `orig` para
   `--dump-forces`, energía con `BH_MAX_N_ENERGY`, `write_timing`).
   - Descartado: refactorizar `c_omp` para compartir código, porque toca el código de C sin necesidad.
3. **Arreglos de GPU de partícula (`d_pos`, `d_mass`, `d_acc`, `d_cost`) reservados una vez**, porque N
   no cambia. El árbol de GPU se copia y se libera en cada paso, porque su número de nodos cambia.
4. **Tiempos:** `ordenamiento`, `arbol` e `integracion` con reloj de pared (CPU); `recorrido` con
   `cudaEvent`, que **incluye las copias CPU ↔ GPU** en la etapa 1. Un paso de calentamiento sin medir
   (la primera llamada a un kernel carga el módulo). En `--timing`, P = 1 (una GPU).
5. **Makefile:** `core_c/*.c` con `gcc`, `barnes_hut.cu` con `nvcc -arch=sm_75 -lineinfo`, enlazado con
   `-fopenmp` (`core_c/traverse.o` contiene la versión OpenMP). Sale `cuda/bh`, que es lo que espera
   `verify.py`. El mismo Makefile sirve en Colab.

**Comprobado:**
- `verify.py` (N = 2000, 100 pasos): PASA en uniforme (θ = 0,5 y 0), plummer y dos_cumulos.
  **Concentrada FALLA en la energía igual que OpenMP y MPI**: la misma deriva, 6,03 en el paso 1, en las
  tres versiones. Es físico (ver `B-mpi.md`, 2026-11-26), no de CUDA; las fuerzas pasan.
- `--dump-forces` contra OpenMP, en el orden original: error relativo máximo 1,7e-15 (FMA).
- `compute-sanitizer` del programa completo (5 pasos con energía y timing): memcheck con
  `--leak-check full`, racecheck, initcheck y synccheck, todos con 0 errores.
- Escala y TDR (plummer, 10 pasos, GTX 1650):

  | N | total | recorrido (con copias) | árbol (CPU) | ordenamiento (CPU) |
  |---|---|---|---|---|
  | 20.000 | 0,79 s | 0,49 s | 0,22 s | 0,03 s |
  | 50.000 | 1,66 s | 1,21 s | 0,31 s | 0,09 s |
  | 100.000 | 2,82 s | 2,39 s | 0,20 s | 0,18 s |
  | 200.000 | 5,64 s | 4,57 s | 0,63 s | 0,37 s |

  Con N = 200.000, el recorrido dura ~0,46 s por paso, por debajo del límite de 2 s del TDR. Como
  referencia, OpenMP con N = 200.000: recorrido de 29,4 s con 1 hilo y 8,3 s con 8 hilos. La GPU, aún con
  copias y en FP64, recorre ~1,8 veces más rápido que 8 hilos de CPU.

### 2026-12-09 — `cuda/barnes_hut_colab.ipynb`: notebook de entrega

1. **El código llega con `git clone`** del repo (es público), con una variable `BRANCH`
   (`PUNTO DE MODIFICACIÓN`): `feat/cuda-recorrido` mientras el PR #14 está abierto, `main` después.
   - Descartado: Google Drive o subir un zip. Son más pasos y es fácil terminar con código viejo.
2. **Se compila con el mismo `Makefile`**, detectando la arquitectura de la GPU asignada
   (`nvidia-smi --query-gpu=compute_cap`), por si Colab no diera una T4.
3. **Celdas en el orden en que se defiende:** GPU → `verify.py` (5 casos; concentrada se reporta, y
   falla en la energía como en todas las versiones) → `compute-sanitizer` (memcheck, racecheck,
   initcheck, synccheck) → `bench.py` (plummer y concentrada, N = 20k a 200k, 10 pasos, 3 repeticiones)
   → tabla y gráfica del desglose por fase → descarga de los CSV y la gráfica.
4. **Sin `pandas`:** no está en `requirements.txt`. Colab lo trae, pero la tabla se arma con `csv` y
   `numpy` para no depender de algo fuera del proyecto y para poder probar el notebook en local.
5. **Gráfica:** barras apiladas al 100 % con la fracción de cada fase por N y el tiempo por paso
   arriba. Responde a la pregunta del informe: qué fase domina y cómo cambia con N.

**Probado en local** (GTX 1650; todas las celdas menos `git clone` y la descarga de Colab, con N = 20k y
50k): compila, `verify.py` da los resultados esperados, `compute-sanitizer` da 0 errores en las 4
herramientas, y `bench.py`, la tabla y la gráfica funcionan. Ya se ve que en concentrada con N = 20k
el árbol en CPU pesa ~43 % del paso: la etapa 2 (árbol de C en GPU) lo va a reducir.
### 2026-12-10 — Sesión de Colab en la T4 (etapa 1)

Notebook corrido completo en Colab con `BRANCH = "main"` (`67ced32`, el merge del PR #14). El `.ipynb`
con las salidas está en `cuda/barnes_hut_colab.ipynb`; los CSV y la gráfica, en `results/`
(`bench_cuda_plummer.csv`, `bench_cuda_concentrada.csv`, `cuda_fases.png`).

- **GPU:** Tesla T4 (sm_75, 15 GB), CUDA 13.0. Compila con el mismo `Makefile` sin cambios.
- **`verify.py`:** mismos resultados que en la GTX 1650, número por número. PASA en uniforme
  (θ = 0,5 y 0), plummer y dos_cumulos; concentrada falla la energía como en todas las versiones.
- **`compute-sanitizer`:** memcheck (`--leak-check full`), racecheck, initcheck y synccheck, 0 errores.
- **Tiempos por paso** (mediana de 3 repeticiones de 10 pasos):

  | N | plummer | concentrada | ordenamiento + árbol (CPU), plummer | ídem, concentrada |
  |---|---|---|---|---|
  | 20.000 | 0,030 s | 0,021 s | 27 % | 40 % |
  | 50.000 | 0,077 s | 0,060 s | 25 % | 39 % |
  | 100.000 | 0,144 s | 0,125 s | 28 % | 39 % |
  | 200.000 | 0,281 s | 0,248 s | 29 % | 41 % |

**Lectura para el informe:**
1. **La T4 es ~2 veces más rápida que la GTX 1650** (plummer, N = 200.000: 0,28 s contra 0,56 s por
   paso), en línea con sus SM (40 contra 14) y con FP64 a 1/32 en las dos.
2. **El tiempo crece casi lineal con N** (0,030 → 0,281 s de 20k a 200k, ×9,4 para ×10 en N): el
   recorrido es O(N log N). Explicación probable, no medida: con N pequeño la GPU no se llena (20.000
   hilos para 40 SM con hasta 1024 hilos cada uno), así que N grande se aprovecha mejor y compensa
   el factor log N.
3. **Amdahl:** el ordenamiento y el árbol corren secuenciales en la CPU de Colab (2 núcleos virtuales,
   lenta) y ya son 25–29 % del paso en plummer y ~40 % en concentrada. Aunque el recorrido fuera
   instantáneo, el paso no bajaría de esa fracción. La etapa 2 (árbol de C en GPU) ataca justo eso.
4. Concentrada es más rápida que plummer en el recorrido (0,145 contra 0,193 s por paso con
   N = 200.000), pero su ordenamiento tarda más (0,061 contra 0,047 s). La causa no está medida
   todavía: hay que separar códigos de Morton, ordenamiento y permutación antes de explicarla.

### 2026-12-10 — Experimento: asignación de partículas a warps (`cuda/experimento_warps.cu`)

**Pregunta:** ¿cuánto se gana asignando a cada warp 32 partículas consecutivas en orden de Morton?
El enunciado pide "mínima divergencia dentro del warp"; esto lo mide.

**Diseño:** mismo árbol (`core_c`) y mismas partículas; solo cambia qué partícula calcula cada hilo:
`morton` (la de `barnes_hut.cu`), `intercalada` (el warp w toma las partículas w, w + W, w + 2W...,
lejanas entre sí) y `aleatoria` (permutación con semilla fija). Se mide solo el kernel con `cudaEvent`
(mediana de 7) y la **eficiencia de warp** = Σ interacciones / (32 · Σ máx. del warp), con el costo
por partícula: un warp avanza al ritmo de su hilo más largo. Se usa porque Colab no tiene `ncu`.
- Descartado: cambiar `particle_of_thread` y recompilar tres veces (lento y fácil de equivocar).
- Descartado: una opción nueva en el CLI de `bh` (rompe el contrato común).

**Predicción previa (B):** la aleatoria sería la más lenta, unas 3×.

**Resultados** (GTX 1650, θ = 0,5; `results/cuda_warps_gtx1650.csv`). Las aceleraciones son idénticas
bit a bit con las tres asignaciones, y `compute-sanitizer` da 0 errores:

| caso | morton | intercalada | aleatoria | eficiencia de warp (morton / aleatoria) |
|---|---|---|---|---|
| plummer, N = 100.000 | 209 ms | 268 ms (1,28×) | 267 ms (1,28×) | 93,6 % / 77,5 % |
| concentrada, N = 100.000 | 216 ms | 279 ms (1,29×) | 278 ms (1,29×) | 93,8 % / 79,2 % |
| uniforme, N = 100.000 | 93 ms | 111 ms (1,20×) | 128 ms (1,39×) | 87,7 % / 75,3 % |
| plummer, N = 20.000 | 42 ms | 51 ms (1,21×) | 51 ms (1,22×) | 89,4 % / 71,9 % |
| **control:** plummer, N = 20.000, θ = 0 | 318 ms | 318 ms (1,00×) | 318 ms (1,00×) | 100 % / 100 % |

**Lectura:**
1. **El orden de Morton gana entre 20 % y 40 %, no 3×.** La predicción falló, y la razón es de diseño.
2. **El control confirma que se mide divergencia:** con θ = 0 todas las partículas recorren el árbol
   completo en el mismo orden, la eficiencia es 100 % y el tiempo es idéntico con las tres asignaciones.
3. **La pérdida de tiempo coincide con la pérdida de eficiencia de warp:** plummer 100k, 93,6 / 77,5 =
   1,21 contra 1,28 medido; plummer 20k, 89,4 / 71,9 = 1,24 contra 1,22. La mayor parte de la
   penalización se explica por el desbalance de iteraciones dentro del warp.
4. **Por qué no es 3×:** con `node_next`, cada iteración del `while` ejecuta el mismo código para un
   nodo, sea cual sea. Hilos en nodos distintos siguen avanzando juntos; solo se separan en el `if` de
   cada iteración (hoja, aceptar o abrir), que es corto. Lo que más cuesta es que el warp da tantas
   vueltas como su hilo más largo. Con recursión o con pila, los subárboles distintos se ejecutarían uno
   tras otro y la penalización sería mayor (no medido).
5. Que Morton tenga ya 88–94 % de eficiencia, y no 100 %, se debe a que las vecinas en la curva no hacen
   exactamente el mismo número de interacciones (sobre todo en los bordes de las celdas).
6. No separado: cuánto de la diferencia viene de la memoria (con Morton, el warp lee los mismos nodos, y
   esas lecturas se sirven juntas). La coincidencia del punto 3 sugiere que es poco: el kernel en FP64
   está limitado por el cálculo, lo que ayuda a ocultar la latencia de memoria (hipótesis, no medida).
   Uniforme con la aleatoria (1,39× contra 1,20× de la intercalada) es el único caso donde la memoria
   parece pesar más.

**Para la demo:** si piden cambiar la asignación a warps, el cambio va en `particle_of_thread`
(`traverse_gpu.cuh`); el resultado no cambia (verificar con `--dump-forces`) y el tiempo de `recorrido`
sube ~20–40 %.

### 2026-12-10 — Decisión: árbol en la CPU por defecto (`--arbol cpu|gpu`)

**Decisión del grupo:** se entrega el árbol construido en la CPU con `core_c`; el árbol en GPU de C
(`tree_gpu.cuh`, PR #16) queda como `--arbol gpu` (`PUNTO DE MODIFICACIÓN` en `parse_args`).
**Dato que la justifica:** en la T4, el paso con el árbol en GPU es 18–32 % más lento (plummer 200k:
0,272 contra 0,337 s). Su fase `arbol` es ~3× más lenta (0,036 contra 0,113 s) porque los kernels usan un
hilo por nodo y los niveles altos quedan en serie (el nivel 0 recorre los N códigos en un hilo).

- **Diseño:** una opción del CLI y no un `#define`, para medir los dos modos con `bench.py --variant` y
  verificarlos con `verify.py --cmd` sin recompilar. `sim_forces` llama a `tree_on_cpu` o `tree_on_gpu`;
  las dos dejan listo un `DeviceTree` y abierto el evento de `recorrido`.
- **Fases:** cada modo mide como su versión original. Con `cpu`, `recorrido` incluye subir árbol, pos y
  mass (como la etapa 1); con `gpu`, esas copias están en `arbol`. Por eso se comparan por el **total**.
- **Pruebas:** `--arbol cpu` da fuerzas idénticas bit a bit a la etapa 1 (`3402dbf^1`). En la T4 y en la
  GTX 1650, `verify.py` (100 pasos) PASA en los dos modos en uniforme (θ = 0,5 y 0), plummer y
  dos_cumulos (concentrada falla solo la energía), y `compute-sanitizer` da 0 errores con las 4
  herramientas en los dos modos.
- **Notebook:** verifica y pasa el sanitizer en los dos modos, y `bench.py` los mide como variantes
  alternadas en cada repetición (misma GPU, misma CPU de Colab). `results/bench_cuda_<tipo>.csv` trae los
  dos (columna `variante`); la gráfica `cuda_fases.png` muestra solo `--arbol cpu`. Se borraron
  `bench_cuda_etapa1_*.csv`: los reemplaza esta medición. La tabla de la sesión de la etapa 1 (arriba)
  queda como historia; sus CSV están en el commit `899a708`.

**Total por paso en la T4** (mediana de 3 repeticiones de 10 pasos):

| N | plummer cpu | plummer gpu | gpu / cpu | concentrada cpu | concentrada gpu | gpu / cpu |
|---|---|---|---|---|---|---|
| 20.000 | 0,041 s | 0,054 s | 1,31 | 0,029 s | 0,037 s | 1,29 |
| 50.000 | 0,079 s | 0,094 s | 1,18 | 0,059 s | 0,075 s | 1,28 |
| 100.000 | 0,145 s | 0,178 s | 1,23 | 0,120 s | 0,146 s | 1,22 |
| 200.000 | 0,272 s | 0,337 s | 1,24 | 0,243 s | 0,321 s | 1,32 |

Con N = 20.000 hay ruido de la CPU de Colab: plummer cpu dio 0,041 s contra 0,030 s en la sesión de la
etapa 1 con el mismo código (fase `arbol` 0,012 s, más que con N = 50.000).

## Pendiente

- Etapa 2 (partículas en la GPU, KDK en kernels): no se hace por ahora. El enunciado no la exige y, con
  el ordenamiento todavía en la CPU, igual habría que bajar las posiciones en cada paso.
- Repetir el experimento de warps en la T4 (N = 200.000): acordar con C quién lo hace.
