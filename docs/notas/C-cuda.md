# Ficha del integrante C — port a CUDA (Colab T4)

Plan y decisiones para la versión CUDA. El port está en la rama `feat/cuda-arbol` (PR #16):
`cuda/tree_gpu.cuh` construye el árbol en la GPU y `sim_forces` mide las fases con `cudaEvent`.

## Estado — prueba de B en GTX 1650 (2026-12-10)

B probó el PR #16 en una copia (GTX 1650, sm_75 igual que la T4), sin tocar la rama:

- El árbol coincide con `core_c`: mismo número de nodos y 8 de los 9 arreglos idénticos bit a bit
  en uniforme, plummer, concentrada y dos_cumulos (N = 50.000). `node_com` difiere ~1e-16 por la
  FMA; con `--fmad=false` son los 9 idénticos.
- `verify.py` da los mismos números que `main`; `compute-sanitizer` (las 4 herramientas) da 0
  errores; N = 1, 2 y 5 funcionan.

Dos bloqueantes corregidos en la rama:

1. `create_children_kernel` recibía `const int64_t *node_n_children` y escribía
   `node_n_children[child] = 0` (no compila). Quitado el `const`.
2. Capacidad fija `2n + 64`: con partículas casi coincidentes cada par forma una cadena de hasta
   21 nodos de un solo hijo (B: 1000 pares a 1e-9 → core_c pide 18.378 nodos; la GPU fallaba con
   "4374 > 4064"). Ahora, como `tree_reserve` en core_c, si un nivel excede la capacidad se
   reservan el doble (o `next` si es más), se copia device→device y se libera la vieja.

**Rendimiento (medido por B, solo árbol + masa, mediana de 5, sin copias):** en su GPU la
construcción en GPU sale más lenta que `core_c` en CPU: 131 contra 76 ms en plummer 200k y 272
contra 106 ms en concentrada 200k. La causa: los kernels dan un hilo por nodo y cada hilo recorre
sus códigos en serie — en el nivel 0 un solo hilo pasa los 200k códigos (21 ms solo en
`count_children`, lo mismo en `create_children`); en el nivel 1 son 8 hilos. Alternativa anotada
como `PUNTO DE MODIFICACIÓN` en `tree_gpu.cuh`: marcar en cada posición k si el octante cambia
respecto de k−1 dentro del padre y escanear esas marcas (por ejemplo con CUB). **Medir en la T4
antes de decidir**: allí la CPU de Colab es más lenta y el resultado puede ser distinto.

## Decisiones previstas

1. **Portar casi función por función desde `core_c/`**: `Vec3` → `float3`/`double3`, `Tree` →
   arreglos `float*` o `double*` en memoria global del device. Mantener los mismos nombres de campo
   para poder comparar fuerzas contra la versión OpenMP con `--dump-forces`.
2. **Árbol aplanado y partículas ordenadas por Morton en el device**. El orden es el mismo que en
   `core_py` y `core_c` (21 bits por eje), así que las fuerzas del paso 0 deben coincidir con las de
   OpenMP dentro del redondeo. Las cajas se recalculan cada paso con una reducción en el device.
3. **Recorrido sin recursión con `node_next`**, igual que en C. Alternativa: pila explícita por hilo;
   sirve si hace falta podar ramas con criterios distintos, pero consume más registros y memoria local
   y aumenta la divergencia. Empezar con `node_next`.
4. **Asignación de partículas a warps por costo**, en la misma idea que OpenMP: reparto por
   interacciones del paso anterior (`PUNTO DE MODIFICACIÓN`). Alternativas: una partícula por hilo
   (simple, pero el coste varía mucho entre cúmulos y borde) o una partícula por warp (menos
   divergencia de control pero más serialized).
5. **Fases con `cudaEvent`**: `ordenamiento`, `arbol`, `recorrido`, `integracion` (y `comunicacion`
   si hiciera falta). El calentamiento se descarta como en las otras versiones.
6. **Sin errores en `compute-sanitizer`**: revisar especialmente el acceso a `node_body_start` en
   hojas con `body_count == 0` (pseudo-hojas) y los índices de `node_next` al salir del subárbol.

## Riesgos conocidos

- Precisión: usar `double` primero para pasar tolerancias; cambiar a `float` solo si el error sigue
  por debajo de `0.10·θ²` en mediana y `0.25·θ²` en p99.
- Energía: `U` es O(N²) y caro en GPU; solo calcularlo si piden `--energy-log` y N es pequeño.
- Colab: el repo se clona en la sesión, `cuda/barnes_hut_colab.ipynb` compila el `.cu` con `nvcc`
  y ejecuta `verify.py` con `--version cuda` (o `--cmd` apuntando a `./cuda/bh`).

## Resultados en la T4 (Etapa 2 — Árbol en GPU)

- **`verify.py --version cuda` (100 pasos):** PASA en uniforme ($\theta=0.5$ y $\theta=0.0$), plummer y dos_cúmulos; concentrada falla la energía como es habitual por la alta densidad.
- **`compute-sanitizer` (las 4 herramientas):** 0 errores (`memcheck`, `racecheck`, `initcheck`, `synccheck`).
- **Comparación Etapa 1 vs Etapa 2 (N = 200.000, 10 pasos, medianas):**
  - plummer etapa 1 (árbol en CPU): ordenamiento 0.472s, árbol 0.346s (solo construcción en CPU), recorrido 1.928s (incluía copias H2D de pos/mass), total 2.813s.
  - plummer etapa 2 (árbol en GPU): ordenamiento 0.460s, árbol 1.128s (~3× más lento, incluye subida de pos, mass y códigos), recorrido 1.765s, total 3.370s (+20% en total).
  - *Nota justa de comparación (`arbol + recorrido`):* 2.274s en la etapa 1 contra 2.893s en la etapa 2. La etapa 2 es **más lenta** (~20% en total, árbol ~3× más lento) debido a que el conteo y creación usan un hilo por nodo, serializando los niveles altos (el nivel 0 procesa 200k códigos en serie). Se conservan los CSV de la etapa 1 como referencia (`results/bench_cuda_etapa1_*.csv`).
- *Nota sobre fases de CPU en Colab:* Las fases de CPU (`ordenamiento`, `integracion`) varían considerablemente entre repeticiones por la sobrecarga/throttling del entorno de Colab (p.ej. integración en concentrada 50k varía de 0.008 a 0.108s), mientras que las de GPU son estables. Esto explica ligeras fluctuaciones puntuales (como en las barras de 50k).

## Pendiente (T4)

- Repetir el experimento de warps de B en la T4 con N = 200.000.

## Preguntas probables en la sustentación

- ¿Por qué `node_next` y no recursión? (CUDA no tiene pila por hilo barata; el salto es un arreglo).
- ¿Cómo se evita la divergencia dentro del warp? (partículas con coste parecido, misma rama de poda
  la mayor parte del tiempo).
- ¿Cómo se valida si Colab no tiene el repo mergeado? (comparar `--dump-forces` contra `c_omp/bh`).
- ¿Por qué el árbol en GPU todavía no gana a la CPU? (un hilo por nodo recorre los códigos en
  serie en los niveles altos; la alternativa es escanear marcas de octante, pendiente de medir en
  la T4).
