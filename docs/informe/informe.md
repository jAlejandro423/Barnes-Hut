# Barnes-Hut paralelo: multiprocessing, MPI, OpenMP y CUDA

<!--
ESQUELETO DEL INFORME (máximo 6 páginas). Cada sección dice:
  presupuesto en palabras · quién la escribe · de dónde sale el material · qué falta.
Regla: todo número sale de un CSV de results/ (máquina de B, salvo CUDA en la T4) o de verificacion.csv.
Presupuesto total ≈ 2.300 palabras de texto + 2 figuras + 4 tablas chicas ≈ 6 páginas.
Estos comentarios se borran al final.
-->

Integrantes: A (Alejandro), B (Jesús), C (Nicolás) · Repositorio: <URL> · Fecha: <fecha>

<!-- 1 línea: máquina de medición. i5-10300H, 4 núcleos físicos / 8 hilos, WSL2; GPU T4 (Colab) y GTX 1650. -->

## 1. Problema y diseño común

<!--
~300 palabras · A · fuente: CLAUDE.md del repo (secciones Física y Arquitectura).
- N cuerpos con G = 1, fuerza suavizada con ε, leapfrog KDK, θ como criterio de apertura.
- Octree construido desde el orden de Morton (63 bits): cada nodo = rango contiguo de partículas.
  Árbol en 9 arreglos planos (SoA), iguales en Python y C; node_next para recorrer sin recursión.
- Dos núcleos con el mismo diseño: core_py (Numba) para mp y MPI; core_c para OpenMP y CUDA.
- Reparto por COSTO (interacciones del paso anterior), no por número de partículas: es lo que
  aguanta las distribuciones de la demo (concentrada, dos cúmulos).
- Contrato común de CLI y salidas: permite verificar y medir todas las versiones con las mismas
  herramientas (verify.py, bench.py).
-->

## 2. Verificación de correctitud

<!--
~250 palabras + 1 tabla · A · fuente: results/verificacion.csv, docstring de tools/verify.py.
- Método: fuerzas del paso 0 contra suma directa N² (tools/direct_sum.py, que no importa core_py);
  se juzgan mediana y p99 del error relativo con límites 0,10·θ² y 0,25·θ²; energía: E0 contra la
  referencia (1e-8) y deriva máxima |E−E0|/|E0| < 1e-3 en 100 pasos. θ = 0 → suma directa exacta (~1e-15).
- TABLA: 4 versiones (+ variantes) × 4 distribuciones, N = 5.000, P = 4. Formato corto: PASA y mediana.
  FALTA: filas de CUDA (B, PR después del #28).
- Hallazgo concentrada: con dt = 1e-3 la energía falla en TODAS las versiones por igual, con las
  fuerzas bien. t_dyn = √(R³/M) ≈ 3e-5. θ = 0 con dt = 1e-6 conserva (6e-6) → no es bug; con θ = 0,5
  hace falta dt = 1e-7. (Reemplaza las tablas de verificación de B-informe y C-informe.)
- 1 línea: el error es igual con P = 1 y P = 4 (el paralelismo no agrega error; B lo midió en MPI).
-->

## 3. Diseño de cada versión

### 3.1 Python con multiprocessing

<!--
~250 palabras · A · fuente: python_mp/main.py, bitácora (30 nov), bench_mp_plummer.csv.
- Padre + P procesos (spawn); partículas, aceleraciones y costos en shared_memory; Pipe para órdenes.
- Dos estrategias: shared (el padre construye el árbol y lo publica en memoria compartida) y local
  (cada proceso reconstruye el árbol completo). Reparto por costo con cumsum + searchsorted.
- Decisión con datos: empatan hasta P = 4; con P = 8 shared es 14 % más rápida (9,10 contra 10,62 s,
  200k) porque en local el árbol se construye P veces (0,2 → 1,5 s en la figura de fases).
  Confirmado en dos máquinas (11 % en la de A).
-->

### 3.2 MPI con mpi4py

<!--
~300 palabras · B (A recorta) · fuente: B-informe.md §Diseño.
- Pasos 1–5 del borrador de B en forma compacta (caja global, reparto Morton/ORB por costo con
  Alltoallv, árbol local, LET podado por caja con Alltoallv, recorrido sobre árbol local + LETs).
- Decisiones: costo y no partículas (desbalance 1,071 → 1,008 en concentrada); solo colectivas.
- Morton contra ORB: ORB comunica menos pero hace 17 % más interacciones → Morton gana con P ≤ 8.
-->

### 3.3 C con OpenMP

<!--
~250 palabras · C (A recorta) · fuente: C-informe.md §Diseño.
- Árbol por niveles en paralelo desde el orden de Morton (mismos índices que core_py).
- Reparto del recorrido por costo en P tramos contiguos (alternativa descartada: schedule(dynamic)).
-->

### 3.4 CUDA

<!--
~300 palabras · C y B (A recorta) · fuente: C-informe.md §Diseño + B-informe.md §CUDA (este manda).
- Árbol en CPU (core_c), recorrido en GPU: un hilo por partícula en orden de Morton (warp = 32
  vecinas), sin recursión con node_next, FP64, fases con cudaEvent, compute-sanitizer 0 errores.
- Decisión --arbol cpu: el árbol en GPU (por niveles) es 18–32 % más lento en la T4; queda como opción.
- Experimento de warps: Morton 20–40 % más rápido que intercalada/aleatoria; control θ = 0 da 1,00×.
-->

## 4. Mediciones y análisis de escalado

<!--
Metodología, 1 párrafo (~100 palabras) · A: bench.py, 10 pasos (sin el de calentamiento), mediana de 3,
variantes alternadas en cada repetición, plummer N = 20k a 200k, P = 1, 2, 4, 8, 12, 16, todas en la
máquina de B. Regla de ruido: repetir si (máx − mín) > 10 % de la mediana; en 200k se cumple.
-->

### 4.1 Escalado de las versiones de CPU

<!--
Figura 1: results/escalado_plummer_200000.png · ~150 palabras · A.
- Con P = 8: mp shared 3,67×, OpenMP 2,97×, MPI Morton 2,40×. Ojo, el speedup engaña sin T(1):
  OpenMP es la más rápida en P = 1 (27,9 s contra 33,4 s) y empata con mp en P = 8 (9,4 contra 9,1 s).
-->

### 4.2 Por qué se aplanan las curvas

<!--
~450 palabras · A (con material de B y C) · Figura 2: results/fases_plummer_200000.png.
Los tres factores que pide el enunciado, cada uno con su dato:
(a) Núcleos físicos frente a hilos virtuales: de 4 a 8 el recorrido baja solo 22–27 % (mp 11,6 → 8,5 s;
    OpenMP 10,8 → 8,4 s): los dos hilos de un núcleo comparten sus unidades de cálculo.
(b) Más procesos que núcleos (P = 12, 16): mp y OpenMP no ganan nada; MPI empeora (14,4 → 20,1 s)
    porque la comunicación sube de 17 % a 57 % del total y los procesos desalojados retrasan cada colectiva.
(c) Fracción secuencial: ordenamiento + árbol = 1,4 % (mp) y 2,2 % (OpenMP) del total con P = 1 → Amdahl
    permite ~3,8× con P = 4 y ~7× con P = 8. Lo medido es mucho menor, así que Amdahl NO explica
    la mayor parte. En MPI sí hay "secuencial" que crece con P: Allgatherv de los N códigos, ORB
    repetido en cada proceso (ordenamiento 0,2 → 5,1 s con P = 16), comunicación del LET.
(d) Ancho de banda de memoria y frecuencia: el recorrido solo (sin comunicación, sin parte serial)
    da 2,8× con P = 4 en mp. Lo que falta hasta 4× es compartir memoria/caché y la bajada de turbo con
    más núcleos activos.
    FALTA EVIDENCIA: experimento de throughput (correr P copias de P = 1 a la vez y ver cuánto se
    alarga cada una). Si se alargan, el límite es el recurso compartido y no la paralelización.
- OpenMP: la fase arbol sube de 0,21 s (P = 4) a 0,55 s (P = 8) en 200k (sobrecarga de la
  construcción por niveles con hyper-threading). OJO: el análisis de C-informe usa su máquina con
  N = 20k y dice que P = 8 es peor que P = 4; en la máquina de B no pasa (9,4 contra 11,4 s). Usar
  los datos de B y conservar el dato del árbol.
-->

### 4.3 Desglose por fase en la GPU

<!--
~200 palabras + 1 tabla · A con C/B · fuente: B-informe.md §CUDA (desglose final), bench_cuda_*.csv, cuda_fases.png.
- Plummer 200k, T4, --arbol cpu: ordenamiento 0,046, árbol 0,036, recorrido 0,188, integración 0,003 s/paso.
- Recorrido ~69 %; la parte en CPU ~30 % es el techo de Amdahl de esta versión.
- Comparación con CPU: un paso en la T4 ≈ 0,27 s contra ≈ 0,9 s/paso del mejor CPU con P = 8 (~3,3×).
  (Comprobar: bench de CPU es total de 10 pasos.)
- Decidir: tabla con N = 20k a 200k o solo 200k + la figura cuda_fases.png.
-->

## 5. Historial de git y trabajo en equipo

<!--
~150 palabras · A · fuente: git log, gh pr list.
- main protegida: solo por PR con 1 aprobación y verify.py en verde; revisión cruzada (B→A, C→B, A→C).
- ~30 PR fusionados, 114 commits, ramas feat/fix/bench/docs de 1–3 días, mensajes tipo(alcance).
- Tags v0.1-correcto (las 4 versiones pasan verify), v1.0-freeze, v1.0-entrega.
- 1 ejemplo de que la revisión sirvió (p. ej. el Makefile sin dependencias de .h en el PR #8, o los
  merges que perdían correcciones en el PR #20).
-->

## 6. Conclusiones

<!--
~150 palabras · A.
- Qué versión conviene según el caso; qué limita a cada una (memoria/HT en CPU, comunicación en MPI,
  la parte en CPU en CUDA); qué se cambiaría con más tiempo (LET con varias cajas, árbol en GPU con scan).
-->
