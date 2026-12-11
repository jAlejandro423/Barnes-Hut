# Borrador de secciones para el informe — MPI y parte de CUDA (B)

Material para que A lo pegue en el informe (6 páginas para las cuatro versiones). Mismo formato que
`C-informe.md`. Números medidos el 2026-12-10 en la máquina de la demo (i5-10300H, 4 núcleos físicos /
8 hilos, WSL2) salvo donde dice T4.

## Versión MPI (`mpi/`, mpi4py)

### Diseño

Cada proceso guarda solo sus partículas. Un paso de fuerzas hace, en este orden:

1. **Caja global** (`Allreduce` MIN/MAX): el mismo cubo en todos, para que las celdas del octree queden
   alineadas entre procesos.
2. **Reparto por costo** (`--partition`): el costo de una partícula son sus interacciones del paso
   anterior. **Morton**: cada proceso junta los códigos y costos de todos (`Allgatherv`) y corta la curva
   en P tramos de igual costo acumulado. **ORB**: junta posiciones y costos y biseca el espacio por
   costo, recursivamente, en el eje de mayor extensión. Las partículas migran con `Alltoall` (conteos) y
   `Alltoallv` (datos).
3. **Árbol local** con `core_py` (el mismo de `python_mp`), sobre el cubo global.
4. **LET** (`mpi/let.py`): para cada otro proceso se poda el árbol local con la caja de sus partículas.
   Un nodo se vuelve pseudo-hoja (solo masa y centro de masa) si el receptor lo aceptaría desde el punto
   más cercano de su caja; si se acepta ahí, se acepta en toda la caja. Intercambio con `Allgather`
   (cajas), `Alltoall` (tamaños) y `Alltoallv` (LET empaquetados). **Nunca viaja el árbol completo.**
5. **Recorrido**: la misma `compute_accelerations` sobre el árbol local y sobre cada LET recibido; se
   suman aceleraciones y costos. El KDK es local.

Decisiones y alternativas:
- **Costo = interacciones del paso anterior**, no número de partículas. Con reparto por partículas, el
  desbalance en concentrada (N = 20.000, P = 4) sube de 1,008 a 1,071.
- **Solo colectivas.** Todos los intercambios son "todos con todos" en el mismo punto del paso; una
  colectiva no puede quedar a medio emparejar si todos la llaman en el mismo orden. Se probó reemplazar
  el `Alltoallv` del LET por `Isend`/`Irecv` + `Waitall`: mismo resultado y mismo tiempo con P = 4.
- **Un LET por caja de proceso.** Descartado: varias cajas por proceso (LET más chico con Morton, más
  código), pendiente si la comunicación domina.
- **Procesos vacíos** (P > N, cortes extremos) siguen llamando a todas las colectivas con conteos 0 y
  una caja vacía: sin eso, el programa se cuelga.

### Verificación (`tools/verify.py`, N = 2.000, 100 pasos, θ = 0,5)

| caso | Morton, P = 4 | ORB, P = 3 |
|---|---|---|
| uniforme | PASA; mediana 3,8e-3, p99 2,0e-2, deriva 3,1e-4 | PASA; 4,2e-3, 2,1e-2, 2,3e-4 |
| plummer | PASA; 2,9e-3, 1,7e-2, 4,5e-5 | PASA; 3,0e-3, 1,6e-2, 4,5e-5 |
| dos_cumulos | PASA; 3,4e-3, 1,4e-2, 3,5e-4 | PASA; 3,9e-3, 1,4e-2, 4,3e-4 |
| concentrada | fuerzas ok (1,3e-2); energía FALLA | fuerzas ok (1,1e-2); energía FALLA |
| uniforme, θ = 0 | PASA; mediana 1,2e-15 (suma directa exacta) | — |

Concentrada falla la energía igual en las cuatro versiones: con dt = 1e-3 la región densa evoluciona
más rápido que el paso de tiempo; con dt menor conserva (es física, no del código). El error de las
fuerzas es el mismo con P = 1 y con P = 4 (mediana 1,30e-2 y 1,29e-2 en concentrada): el LET no agrega
error.

### Mediciones y análisis de escalado

`bench.py`, Morton y ORB alternadas en cada repetición, 10 pasos, mediana de 3
(`results/bench_mpi_plummer.csv`, `results/bench_mpi_concentrada.csv`). Speedup con N = 200.000:

| P | plummer Morton | plummer ORB | concentrada Morton | concentrada ORB |
|---|---|---|---|---|
| 1 | 34,7 s | 34,4 s | 24,6 s | 24,0 s |
| 2 | 1,79× | 1,61× | 1,72× | 1,61× |
| 4 | **2,46×** | 2,01× | **2,20×** | 2,09× |
| 8 | 2,40× | 1,91× | 2,00× | 1,18×* |
| 16 | 1,72× | 1,04× | 1,41× | 0,89× |

\* Muy ruidoso (13 a 27 s entre repeticiones). Con N = 20.000 el patrón es igual con speedups menores
(Morton plummer: 1,88× / 2,69× / 2,60× / 1,24×).

Desglose, plummer 200k, Morton (proceso más lento por fase, segundos en 10 pasos):

| P | recorrido | comunicación | ordenamiento | total | comunicación / total |
|---|---|---|---|---|---|
| 1 | 33,6 | 0,6 | 0,3 | 34,7 | 2 % |
| 4 | 11,2 | 2,4 | 0,3 | 14,1 | 17 % |
| 8 | 9,4 | 4,6 | 0,5 | 14,4 | 32 % |
| 16 | 8,3 | 11,6 | 0,3 | 20,2 | 57 % |

**Núcleos físicos frente a hilos virtuales.** El óptimo es P = 4, los núcleos físicos. De 4 a 8 el
recorrido baja solo 16 % (11,2 → 9,4 s): los dos hilos de Hyper-Threading de un núcleo comparten sus
unidades de cálculo. En la misma máquina, `python_mp` y OpenMP sí ganan ~1,3× de 4 a 8
(`results/bench_mp_plummer.csv`, `bench_omp_plummer.csv`), porque no comunican; en MPI la comunicación
se duplica en ese salto (2,4 → 4,6 s) y se come la ganancia.

| P (N = 200.000, plummer) | mp shared | OpenMP | MPI Morton |
|---|---|---|---|
| 4 | 2,74× | 2,45× | 2,46× |
| 8 | 3,67× | 2,97× | 2,40× |
| 16 | 3,62× | 3,11× | 1,72× |

**Más procesos que hilos (P = 16).** El tiempo empeora. La fase `comunicacion` incluye construir el
LET y **esperar en las colectivas**: con 16 procesos en 8 hilos, el sistema operativo desaloja procesos,
y todos esperan en cada `Allgatherv`/`Alltoallv` al que llega último. Separando la espera con un
`Barrier` (receta de la guía de la demo), el reparto ingenuo por partículas sube la espera de 0,19 a
0,32 s en concentrada 200k con P = 4: el desbalance aparece como espera, no como transferencia.

**Fracción secuencial.** Hay trabajo que no se divide entre procesos: cada proceso junta los N códigos
(Morton) o las N posiciones (ORB) para calcular los cortes, y la comunicación del LET crece con P (de
2 % a 57 % del total). Con ORB además la bisección completa se repite en cada proceso: `ordenamiento`
pasa de 0,2 s con P = 1 a 5,1 s con P = 16. Por eso ORB se aplana antes que Morton.

**Morton frente a ORB.** Los dos quedan balanceados por costo (desbalance ≤ 1,004 con P = 4). Morton
gana porque hace menos trabajo total: con P = 4, ORB hace 17 % más interacciones en plummer (92,3 M
contra 79,0 M por proceso) y 15 % más en concentrada. Hipótesis (no medida): los dominios de Morton son
celdas enteras del octree y los cortes de ORB parten celdas, que llegan en pedazos en varios LET. A
cambio, ORB comunica menos: en concentrada 20k con P = 4, cada proceso recibe ~2.500 partículas en LET
con ORB y ~14.300 con Morton (casi todas las de los demás), porque las cajas de ORB son compactas.
Con P ≤ 8 en una máquina, el cálculo extra pesa más que la comunicación ahorrada.

## CUDA: lo que cambió desde `C-informe.md`

El borrador de C es anterior a la decisión del árbol y a la última sesión en la T4. Para reemplazar
sus `[T4 pendiente]`:

- **Decisión: árbol en la CPU por defecto** (`--arbol cpu|gpu`, PR #23). El árbol en GPU de C queda
  como `--arbol gpu`. Medido en la T4 en la misma sesión, con los dos modos alternados (total por paso):

  | N | plummer cpu | plummer gpu | concentrada cpu | concentrada gpu |
  |---|---|---|---|---|
  | 20.000 | 0,041 s | 0,054 s | 0,029 s | 0,037 s |
  | 50.000 | 0,079 s | 0,094 s | 0,059 s | 0,075 s |
  | 100.000 | 0,145 s | 0,178 s | 0,120 s | 0,146 s |
  | 200.000 | 0,272 s | 0,337 s | 0,243 s | 0,321 s |

  El árbol en GPU es 18–32 % más lento en todos los casos: su fase `arbol` es ~3× la de la CPU porque
  los kernels usan un hilo por nodo y los niveles altos quedan en serie. Lo que se entrega es la
  construcción en CPU; la comparación queda como resultado medido.
- **Verificación en la T4** (ya no pendiente): `verify.py` PASA en uniforme (θ = 0,5 y 0), plummer y
  dos_cumulos con los dos modos, y `compute-sanitizer` (memcheck, racecheck, initcheck, synccheck) da 0
  errores en los dos. El notebook entregado tiene esa sesión.
- **Desglose por fase entregado** (`--arbol cpu`, plummer 200k en la T4): ordenamiento 0,046 s, árbol
  0,036 s, recorrido 0,188 s (incluye subir árbol, pos y mass), integración 0,003 s. El recorrido es
  ~69 % del paso; ordenamiento + árbol en la CPU, ~30 %: por Amdahl, aunque el kernel fuera
  instantáneo el paso no bajaría de ese 30 %.
- **Recorrido** (B, `traverse_gpu.cuh`): un hilo por partícula en orden de Morton (un warp = 32 vecinas,
  que recorren casi los mismos nodos), recorrido sin recursión con `node_next`, FP64, árbol plano
  copiado con `cudaMemcpy` en un `DeviceTree` de 9 arreglos. 62 registros por hilo: ocupación completa.
  El experimento de warps (ya en el borrador de C) mide 20–40 % de ganancia de Morton; queda pendiente
  repetirlo en la T4 con N = 200.000.
- **La demo en la GTX 1650** (la única GPU del grupo): Windows mata kernels de más de 2 s (TDR) en la GPU
  que maneja la pantalla. Medido: kernels de hasta 4,7 s terminan porque la 1650 no maneja la pantalla
  del portátil. Con un proyector por HDMI podría aplicarse; regla segura: con N = 200.000, θ ≥ 0,3.

## Si hay que recortar (sugerencia para A)

El borrador tiene ~1.600 palabras y el informe es de 6 páginas para las cuatro versiones.
1. **No cortar:** la tabla de speedup de MPI, el desglose por fase y los párrafos de núcleos físicos
   frente a virtuales, más procesos que hilos y fracción secuencial (es lo que pide el enunciado).
2. **Se puede resumir a una o dos líneas:** la tabla de verificación ("PASA en uniforme, plummer y
   dos_cumulos con Morton y ORB; concentrada falla la energía como en todas") y las decisiones de diseño.
3. **Puede quedar solo en el repositorio:** la tabla comparativa entre versiones (A tiene sus datos), el
   detalle del recorrido en CUDA y el TDR (sirven para la sustentación y la demo, no para el informe).
