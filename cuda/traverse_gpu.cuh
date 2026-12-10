/* Recorrido del árbol en la GPU: un hilo por partícula, sin recursión (punteros node_next).
 *
 * Port casi línea a línea de core_c/traverse.c (bh_accel_one). Las partículas llegan ordenadas por
 * Morton: los 32 hilos de un warp son partículas vecinas en el espacio, recorren casi los mismos nodos y
 * toman casi las mismas decisiones (abrir o aceptar). Eso es lo que mantiene baja la divergencia.
 */
#ifndef BH_TRAVERSE_GPU_CUH
#define BH_TRAVERSE_GPU_CUH

#include "device_tree.cuh"

#define BLOCK_SIZE 128   /* PUNTO DE MODIFICACIÓN: hilos por bloque (múltiplo de 32, el tamaño del warp) */

/* Aceleración que la masa m en (dx, dy, dz) ejerce sobre el origen, con suavizado eps2 = ε².
 * Se salta el par si r2·sqrt(r2) == 0 (ε = 0 y puntos coincidentes), igual que en core_c y core_py. */
__device__ void pair_accel(double dx, double dy, double dz, double m, double eps2,
                           double *ax, double *ay, double *az)
{
    double r2 = dx * dx + dy * dy + dz * dz + eps2;
    double r3 = r2 * sqrt(r2);
    if (r3 == 0.0) return;
    double factor = m / r3;
    *ax += factor * dx;
    *ay += factor * dy;
    *az += factor * dz;
}

/* PUNTO DE MODIFICACIÓN: criterio de apertura θ. Se acepta la celda como una sola masa si
 * tamaño / distancia < θ, al cuadrado: (2·half)² < θ²·d², con d medida al centro de masa.
 * Alternativas: distancia al centro geométrico (node_center) o exigir además d > 2·half. */
__device__ bool accept_cell(double half, double d2, double theta)
{
    double size = 2.0 * half;
    return size * size < theta * theta * d2;
}

/* Aceleración sobre el punto (x, y, z) recorriendo el árbol sin recursión. -> interacciones contadas.
 * node_next[node] = siguiente nodo si NO se baja por este subárbol; -1 = fin del recorrido. */
__device__ int64_t accel_one(DeviceTree tree, const Vec3 *src_pos, const double *src_mass,
                             double x, double y, double z, double theta, double eps2,
                             double *ax, double *ay, double *az)
{
    int64_t interactions = 0;
    int64_t node = 0;                                   /* raíz */
    while (node != -1) {
        if (tree.node_n_children[node] == 0) {          /* hoja */
            int64_t count = tree.node_body_count[node];
            if (count > 0) {                            /* suma directa con sus partículas */
                int64_t start = tree.node_body_start[node];
                for (int64_t b = start; b < start + count; b++) {
                    pair_accel(src_pos[b].x - x, src_pos[b].y - y, src_pos[b].z - z, src_mass[b],
                               eps2, ax, ay, az);
                    interactions++;
                }
            } else {                                    /* pseudo-hoja (LET): masa puntual */
                pair_accel(tree.node_com[node].x - x, tree.node_com[node].y - y,
                           tree.node_com[node].z - z, tree.node_mass[node], eps2, ax, ay, az);
                interactions++;
            }
            node = tree.node_next[node];
            continue;
        }
        double dx = tree.node_com[node].x - x;
        double dy = tree.node_com[node].y - y;
        double dz = tree.node_com[node].z - z;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (accept_cell(tree.node_half[node], d2, theta)) {
            pair_accel(dx, dy, dz, tree.node_mass[node], eps2, ax, ay, az);
            interactions++;
            node = tree.node_next[node];                /* se salta el subárbol */
        } else {
            node = tree.node_first_child[node];         /* se abre la celda */
        }
    }
    return interactions;
}

/* PUNTO DE MODIFICACIÓN: asignación de partículas a hilos (y por tanto a warps).
 * Identidad: el hilo t calcula la partícula t, y un warp toma 32 partículas consecutivas en Morton
 * (vecinas en el espacio, poca divergencia). Alternativa para mostrar el efecto, intercalada:
 *     return (t % 32) * (n / 32) + t / 32;     (válida si n es múltiplo de 32)
 * cada warp mezcla partículas lejanas y diverge mucho más. */
__device__ int64_t particle_of_thread(int64_t t, int64_t n)
{
    return t;
}

/* Kernel: cada hilo calcula la aceleración y el costo de UNA partícula. pos, mass, acc y cost son
 * arreglos de la GPU de n elementos, en orden de Morton. Cada hilo escribe solo acc[i] y cost[i] de su
 * partícula: no hay dos hilos escribiendo la misma posición, así que no hay condición de carrera. */
__global__ void accelerations_kernel(DeviceTree tree, const Vec3 *pos, const double *mass, int64_t n,
                                     double theta, double eps, Vec3 *acc, int64_t *cost)
{
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;          /* el último bloque tiene hilos de sobra: no hacen nada */
    int64_t i = particle_of_thread(t, n);
    double ax = 0.0, ay = 0.0, az = 0.0;
    cost[i] = accel_one(tree, pos, mass, pos[i].x, pos[i].y, pos[i].z, theta, eps * eps, &ax, &ay, &az);
    acc[i].x = ax;
    acc[i].y = ay;
    acc[i].z = az;
}

/* Lanza el kernel con un hilo por partícula. Todos los punteros son de la GPU. Misma firma (y mismo
 * resultado) que bh_compute_accelerations de core_c con tgt = src.
 * El lanzamiento es ASÍNCRONO: la función regresa antes de que el kernel termine. El siguiente
 * cudaMemcpy (o un cudaEventSynchronize) espera a que acabe. */
static void compute_accelerations_gpu(DeviceTree tree, const Vec3 *pos, const double *mass, int64_t n,
                                      double theta, double eps, Vec3 *acc, int64_t *cost)
{
    if (n == 0) return;                                         /* 0 bloques es un error de CUDA */
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;         /* redondeo hacia arriba */
    accelerations_kernel<<<(unsigned int)blocks, BLOCK_SIZE>>>(tree, pos, mass, n, theta, eps, acc, cost);
    CUDA_CHECK(cudaGetLastError());                             /* errores de configuración del lanzamiento */
}

#endif
