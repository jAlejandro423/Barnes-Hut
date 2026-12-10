# Borrador de secciones para el informe — OpenMP y CUDA (C)

Listo para que A lo pegue en el informe (6 páginas para las cuatro versiones; este es el material de
las dos de C). Lo que falta va marcado **[T4 pendiente]**: son las mediciones de la sesión de Colab.

## Versión OpenMP (`c_omp/`)

### Diseño

Núcleo en C (`core_c/`) con los mismos 9 arreglos `node_*`, el mismo orden de Morton y el mismo
contrato CLI que las demás versiones. Tres decisiones con alternativas:

- **Árbol por niveles en paralelo**: cada nivel cuenta los tramos de octantes de cada padre en
  paralelo, asigna rangos contiguos de hijos en orden de padre y crea los hijos en paralelo.
  Descartado: un solo hilo construyendo (la fase `arbol` era el 40 % del tiempo en plummer con 8
  hilos). La topología e índices quedan idénticos a `core_py`.
- **Reparto del recorrido por costo**: las partículas ordenadas se parten en P tramos de igual
  interacción acumulada del paso anterior (`PUNTO DE MODIFICACIÓN`). Descartado:
  `schedule(dynamic, 64)`, más simple pero con peor localidad y sin aprovechar el historial.
- **Energía solo si N ≤ 5000**: U es O(N²); con N mayor se avisa y no se escribe el CSV
  (`PUNTO DE MODIFICACIÓN` en `common.h`).

Masas/CM en un solo hilo (O(N) frente al recorrido), `--workers` manda sobre `OMP_NUM_THREADS`,
medición con `omp_get_wtime` por fase y calentamiento de 64 partículas sin medir.

### Verificación (`tools/verify.py`, fuerzas vs suma directa + energía)

| caso | resultado |
| --- | --- |
| uniforme, N=5000, θ=0.5, P=4 | PASA; mediana 3.3e-3, p99 1.8e-2, deriva 1.3e-5 |
| plummer, N=5000, θ=0.5, P=8 | PASA; mediana 2.1e-3, p99 1.5e-2, deriva 4.9e-6 |
| dos_cumulos, N=5000, θ=0.5, P=4, dt=1e-4 | PASA; mediana 2.4e-3, p99 1.4e-2, deriva 3.9e-6 |
| concentrada, N=5000, θ=0.5, dt=1e-6 | FALLA por energía (deriva 3.8e-3); con dt=1e-7 PASA (2.7e-5) — el árbol está bien: es el tiempo dinámico de la nube |
| uniforme, N=2000, θ=0, P=2 | PASA; mediana 1.4e-15 (suma directa exacta) |

### Mediciones y análisis de escalado

Mediana de 3 corridas con `bench.py` (N = 20.000, 20 pasos, θ = 0.5; WSL2 con 4 núcleos físicos /
8 hilos), 2026-12-10. Totales por paso (s):

| distribución | P=1 | P=2 | P=4 | P=8 | speedup P=4 / P=8 |
| --- | --- | --- | --- | --- | --- |
| uniforme | 2.374 | 1.469 | 1.154 | 1.619 | 2.06 / 1.47 |
| plummer | 6.413 | 4.229 | 3.250 | 3.588 | 1.97 / 1.79 |
| dos_cumulos | 5.656 | 2.970 | 2.037 | 1.914 | 2.78 / 2.96 |

Desglose de las dos fases que mandan (s/paso):

| caso | fase | P=1 | P=2 | P=4 | P=8 |
| --- | --- | --- | --- | --- | --- |
| uniforme | recorrido | 0.111 | 0.066 | 0.048 | 0.041 |
| uniforme | arbol | 0.005 | 0.004 | 0.005 | 0.032 |
| plummer | recorrido | 0.312 | 0.202 | 0.140 | 0.107 |
| plummer | arbol | 0.005 | 0.005 | 0.014 | 0.056 |
| dos_cumulos | recorrido | 0.273 | 0.141 | 0.093 | 0.076 |
| dos_cumulos | arbol | 0.006 | 0.004 | 0.004 | 0.013 |

**Lectura.** El `recorrido` escala hasta P=8 (2.7× / 2.9× / 3.6× contra P=1) pero sublineal: queda
fracción serial (masas/CM en un hilo, integración, reparto) y el acceso a los arreglos del árbol
empieza a limitar el ancho de banda. El cuello de botella real aparece con **más hilos que núcleos
físicos**: de P=4 a P=8 la fase `arbol` crece ×6.3 (uniforme), ×4.0 (plummer) y ×3.1 (dos_cumulos)
—la construcción paralela con dos hilos por núcleo compite por recursos y su sobrecarga gana—, y
tira el total en uniforme y plummer (P=8 termina peor que P=4). En `dos_cumulos` el recorrido es
tan dominante que el resto compensa y P=8 sigue siendo el mejor. Por eso la predicción "de 4 a 8
hilos mejora menos" se cumple por dos razones distintas: rendimiento decreciente del recorrido y
colapso de la construcción.

## Versión CUDA (`cuda/`)

### Diseño

Dos etapas con el mismo contrato. **Etapa 1** (notebook, sesión ya probada en T4): ordenamiento y
árbol en CPU (`core_c`), recorrido en GPU —una partícula por hilo en orden de Morton, de modo que
un warp toma 32 vecinas—, `node_next` en vez de recursión (CUDA no tiene pila por hilo barata), KDK
en CPU, fases medidas con `cudaEvent`. **Etapa 2** (PR #16): la construcción del octree y la
masa/CM pasan a la GPU (`tree_gpu.cuh`) —por niveles desde los códigos Morton ordenados, scan de
`first_child` en host (≤22 niveles), `node_next` fijado al crear los hijos, hojas de 1 partícula
salvo `MAX_DEPTH = 21`, y crecimiento de capacidad por duplicación como `tree_reserve` de `core_c`
para soportar colisiones—; pos/mass/códigos se suben cada paso y la fase `arbol` los incluye.

### Verificación

- Etapa 1 en T4: `verify.py` en verde (PR #15) y `compute-sanitizer` sin errores.
- Etapa 2 probada por B en una GTX 1650 (sm_75, igual que la T4): árbol con el mismo número de
  nodos que `core_c` y 8 de los 9 arreglos idénticos bit a bit en 4 distribuciones (N = 50.000);
  `node_com` difiere ~1e-16 por FMA y con `--fmad=false` son los 9; `verify.py` da los mismos
  números que `main`; sanitizer 0 errores; N = 1, 2 y 5 funcionan. Dos bloqueantes corregidos:
  un `const` que no compilaba y la capacidad fija del árbol con colisiones. **[T4 pendiente]**
  repetir `verify.py --version cuda`, sanitizer y la comparación de los 9 arreglos en la T4.

### Mediciones

Etapa 1 en T4 (mediana, segundos por paso; `results/bench_cuda_*.csv`):

| plummer | N=20k | N=50k | N=100k | N=200k |
| --- | --- | --- | --- | --- |
| ordenamiento (CPU) | 0.0041 | 0.0112 | 0.0237 | 0.0472 |
| arbol (CPU) | 0.0040 | 0.0083 | 0.0170 | 0.0346 |
| recorrido (GPU) | 0.0211 | 0.0571 | 0.1014 | 0.1928 |
| integracion (CPU) | 0.0004 | 0.0005 | 0.0020 | 0.0024 |
| **total** | 0.0296 | 0.0771 | 0.1437 | 0.2813 |

| concentrada | N=20k | N=50k | N=100k | N=200k |
| --- | --- | --- | --- | --- |
| ordenamiento (CPU) | 0.0052 | 0.0138 | 0.0293 | 0.0607 |
| arbol (CPU) | 0.0033 | 0.0094 | 0.0195 | 0.0411 |
| recorrido (GPU) | 0.0125 | 0.0358 | 0.0756 | 0.1446 |
| integracion (CPU) | 0.0001 | 0.0006 | 0.0019 | 0.0031 |
| **total** | 0.0211 | 0.0601 | 0.1253 | 0.2483 |

El `recorrido` domina (~65–70 % del total) y crece lineal con N; en plummer el ordenamiento en CPU
también pesa. La etapa 2 mueve `arbol` a la GPU: **[T4 pendiente]** el desglose nuevo para comparar.

**Asignación a warps** (experimento de B, `cuda/experimento_warps.cu`, GTX 1650, θ=0,5): Morton
contra intercalada/aleatoria, mediana de 7, solo el kernel:

| caso | morton | intercalada | aleatoria | eficiencia warp (morton / aleatoria) |
| --- | --- | --- | --- | --- |
| plummer, N=100k | 209 ms | 1,28× | 1,28× | 93,6 % / 77,5 % |
| concentrada, N=100k | 216 ms | 1,29× | 1,29× | 93,8 % / 79,2 % |
| uniforme, N=100k | 93 ms | 1,20× | 1,39× | 87,7 % / 75,3 % |
| control θ=0, plummer 20k | 318 ms | 1,00× | 1,00× | 100 % / 100 % |

Morton gana 20–40 % y el control con θ=0 (todos los hilos recorren igual) da 1,00×: lo medido es
divergencia dentro del warp, no otra cosa. Las aceleraciones son idénticas bit a bit con las tres
asignaciones. **[T4 pendiente]** repetir con N = 200.000.

**Rendimiento del árbol en GPU** (B, GTX 1650, solo árbol + masa, mediana de 5): la construcción en
GPU todavía sale más lenta que `core_c` en CPU (131 vs 76 ms en plummer 200k; 272 vs 106 ms en
concentrada 200k). La causa está medida: los kernels dan un hilo por nodo y cada hilo recorre sus
códigos en serie —en el nivel 0 un solo hilo pasa los 200k códigos (21 ms en `count_children` y lo
mismo en `create_children`)—, así que la fracción serial domina. La alternativa es marcar en cada
posición k si el octante cambia respecto de k−1 dentro del padre y escanear esas marcas (CUB);
está anotada como `PUNTO DE MODIFICACIÓN` y **[T4 pendiente]** medirla antes de decidir, porque la
CPU de Colab es más lenta y el resultado puede cambiar.
