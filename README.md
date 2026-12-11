# Barnes-Hut paralelo

Simulación gravitacional de N cuerpos con el algoritmo de Barnes-Hut (octree, criterio de apertura θ,
suavizado ε, G = 1, integrador leapfrog), paralelizada en cuatro versiones:

| Carpeta      | Versión                                   |
| ------------ | ----------------------------------------- |
| `python_mp/` | Python con `multiprocessing`              |
| `mpi/`       | MPI con mpi4py                            |
| `c_omp/`     | C con OpenMP                              |
| `cuda/`      | CUDA en Google Colab (GPU T4)             |

Las versiones de Python comparten el núcleo `core_py/` (NumPy + Numba); las de C y CUDA comparten el
diseño de `core_c/`. Las herramientas comunes (generador de distribuciones, suma directa N²,
verificación y mediciones) están en `tools/`.

## Instalación (Linux o WSL2)

```bash
sudo apt install openmpi-bin libopenmpi-dev build-essential
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
# Generar una distribución (uniforme, plummer, dos_cumulos, concentrada)
python tools/gen_dist.py --tipo plummer --n 200000 --seed 42 -o data/p200k.txt

# Correr cada versión
python python_mp/main.py --input data/p200k.txt --workers 4 --strategy shared      # o local
mpirun -n 4 python mpi/main.py --input data/p200k.txt --partition morton            # o orb
make -C c_omp && ./c_omp/bh --input data/p200k.txt --workers 4
make -C cuda && ./cuda/bh --input data/p200k.txt --arbol cpu                        # o gpu
```

Todas las versiones aceptan la misma interfaz:
`--input --steps --dt --theta --eps --workers --partition --dump-forces --energy-log --timing`.
En MPI, `--oversubscribe` permite más procesos que núcleos. La versión CUDA también corre en Colab
con `cuda/barnes_hut_colab.ipynb`, que trae la sesión probada en una T4.

## Herramientas (`tools/`)

| Herramienta | Para qué |
| ----------- | -------- |
| `gen_dist.py` | Genera las cuatro distribuciones con semilla fija. |
| `direct_sum.py` | Suma directa O(N²), la referencia de fuerzas y energía. |
| `verify.py` | Correctitud: fuerzas del paso 0 contra la suma directa y conservación de la energía. |
| `bench.py` | Escalado con varios P y repeticiones; CSV por fase. |
| `plot.py` | Gráficas de escalado y desglose por fase a partir de los CSV de `bench.py`. |
| `demo.py` | Demo en vivo: corre las versiones sobre una distribución y comprueba fuerzas con N completo. |

```bash
# Verificar (N = 5000, 100 pasos); --variante agrega argumentos a la versión, --resumen agrega una fila al CSV
python tools/verify.py --version omp --workers 4 --tipo plummer
python tools/verify.py --version mpi --variante "--partition orb" --workers 4 --resumen results/verificacion.csv

# Medir escalado alternando variantes en cada repetición
python tools/bench.py --version mp --variant "--strategy shared" --variant "--strategy local" --procs 1 2 4 8

# Gráficas del informe
python tools/plot.py --n 200000

# Demo con una distribución desconocida
python tools/demo.py --input distribucion.txt --versions mp mpi omp cuda --workers 4
```

Para distribuciones muy densas (como `concentrada`), la energía solo se conserva con un `--dt` mucho
menor que el tiempo dinámico √(R³/M) de la región densa: con θ = 0,5 hace falta `--dt 1e-7`.

## Formato de entrada

Archivo de texto con N filas y 7 columnas: `x y z vx vy vz m`.

## Resultados y documentación

- `results/verificacion.csv`: las 7 configuraciones (mp shared/local, MPI Morton/ORB, OpenMP,
  CUDA con árbol en CPU/GPU) pasan `verify.py` en las cuatro distribuciones.
- `results/bench_*.csv`: escalado por fase (máquina de la demo: i5-10300H, 4 núcleos / 8 hilos;
  CUDA en una T4). `results/throughput/`: copias independientes para medir el techo del hardware.
- `results/*.png`: gráficas del informe.
- `docs/informe/`: informe final (LaTeX y PDF).
- `docs/notas/`: notas de diseño de cada integrante y la guía de modificaciones para la demo de MPI.

## Equipo

| Integrante | Rol principal | Segundo dueño de |
| ---------- | ------------- | ---------------- |
| A | Herramientas comunes, núcleo Python (árbol), Python multiprocessing, informe | MPI |
| B | MPI, núcleo Python (Morton y recorrido), recorrido en CUDA | CUDA |
| C | Núcleo C, OpenMP y CUDA | Python multiprocessing |
