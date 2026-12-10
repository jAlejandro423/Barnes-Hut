#ifndef BH_TREE_GPU_CUH
#define BH_TREE_GPU_CUH

/* Construcción del octree y masa/centro de masa en la GPU.
 * Mismos 9 arreglos node_* que core_c/tree.c (DeviceTree), raíz en índice 0.
 * Entrada: códigos de Morton YA ORDENADOS (mismo orden que core_c) y n partículas.
 *
 * Diseño:
 * - Construcción por niveles (top-down), igual que core_c: (1) kernel cuenta hijos por nodo,
 *   (2) scan de n_children en host para asignar rangos first_child contiguos, (3) kernel crea hijos.
 *   Se repite por nivel; los límites de nivel se guardan para el bottom-up.
 * - node_next se fija al crear hijos (hermano siguiente, o next del padre en el último hijo),
 *   equivalente al DFS de bh_link_next pero sin pasada extra.
 * - Masa/centro de masa: kernel bottom-up por niveles (del más profundo a la raíz); cada hilo procesa
 *   un nodo y los hijos ya están calculados. Pseudo-hojas (body_count==0) se dejan intactas.
 * Alternativas: link_next con DFS serial en un kernel; scan de hijos en device (Thrust/CUB).
 * Aquí scan en host por nivel (<=22 niveles, copia pequeña).
 */
#include "device_tree.cuh"

#define BH_TREE_BLOCK 256  /* PUNTO DE MODIFICACIÓN: hilos por bloque para kernels de árbol */

typedef struct {
    int64_t starts[BH_MAX_DEPTH + 4];
    int64_t ends[BH_MAX_DEPTH + 4];
    int n_levels;
} TreeLevels;

__device__ __forceinline__ int octant_at_level_gpu(uint64_t code, int level) {
    /* mismo convenio que core_c: nivel 0 lee los bits más significativos */
    return (int)((code >> (3 * (20 - level))) & 7ULL);
}

__device__ __forceinline__ int is_leaf_candidate_gpu(int64_t count, int level) {
    /* PUNTO DE MODIFICACIÓN: BH_LEAF_SIZE / BH_MAX_DEPTH en common.h */
    return count <= BH_LEAF_SIZE || level >= BH_MAX_DEPTH || level >= BH_BITS_PER_AXIS;
}

/* Paso 1: cuenta cuántos hijos (tramos de octante) tiene cada nodo del nivel.
 * CONOCIDO (B, GTX 1650): un hilo por nodo recorre sus códigos en serie; en el nivel 0 un solo
 * hilo pasa los 200k códigos (~21 ms, y lo mismo en create_children). Alternativa: marcar en cada
 * k si el octante cambia respecto de k-1 dentro del padre y escanear las marcas (CUB).
 * PUNTO DE MODIFICACIÓN: paralelizar el conteo/creación por partícula. Medir en la T4 antes de
 * decidir (la CPU de Colab es más lenta que la de la máquina de B). */
__global__ void count_children_kernel(const uint64_t *codes,
    const int64_t *node_body_start, const int64_t *node_body_count, const int64_t *node_level,
    int64_t *node_n_children, int64_t *node_first_child,
    int64_t level_start, int64_t level_end)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t p = level_start + tid;
    if (p >= level_end) return;
    int64_t count = node_body_count[p];
    int level = (int)node_level[p];
    int64_t n_children = 0;
    if (!is_leaf_candidate_gpu(count, level)) {
        int64_t k = node_body_start[p];
        int64_t end = k + count;
        while (k < end) {
            int octant = octant_at_level_gpu(codes[k], level);
            n_children++;
            while (k < end && octant_at_level_gpu(codes[k], level) == octant) k++;
        }
    }
    node_n_children[p] = n_children;
    node_first_child[p] = -1;
}

/* Paso 3: crea los hijos. first_child ya viene asignado (scan en host). */
__global__ void create_children_kernel(const uint64_t *codes,
    Vec3 *node_center, double *node_half, double *node_mass, Vec3 *node_com,
    int64_t *node_first_child, int64_t *node_n_children, int64_t *node_body_start,
    int64_t *node_body_count, int64_t *node_next, int64_t *node_level,
    int64_t level_start, int64_t level_end)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t p = level_start + tid;
    if (p >= level_end) return;
    int64_t n_children = node_n_children[p];
    if (n_children == 0) return;

    int level = (int)node_level[p];
    double child_half = 0.5 * node_half[p];
    int64_t k = node_body_start[p];
    int64_t end = k + node_body_count[p];
    int64_t child = node_first_child[p];
    while (k < end) {
        int octant = octant_at_level_gpu(codes[k], level);
        int64_t k_end = k + 1;
        while (k_end < end && octant_at_level_gpu(codes[k_end], level) == octant) k_end++;

        int bit_x = (octant >> 2) & 1;
        int bit_y = (octant >> 1) & 1;
        int bit_z = octant & 1;
        node_center[child].x = node_center[p].x + (2 * bit_x - 1) * child_half;
        node_center[child].y = node_center[p].y + (2 * bit_y - 1) * child_half;
        node_center[child].z = node_center[p].z + (2 * bit_z - 1) * child_half;
        node_half[child] = child_half;
        node_mass[child] = 0.0;
        node_com[child].x = 0.0; node_com[child].y = 0.0; node_com[child].z = 0.0;
        node_first_child[child] = -1;
        node_n_children[child] = 0;
        node_body_start[child] = k;
        node_body_count[child] = k_end - k;
        /* node_next: hermano siguiente o, si es el último, el next del padre (equivale a link_next DFS). */
        node_next[child] = (child < node_first_child[p] + n_children - 1) ? (child + 1) : node_next[p];
        node_level[child] = level + 1;

        child++;
        k = k_end;
    }
}

/* Inicializa la raíz (nodo 0). */
__global__ void init_root_kernel(Vec3 *node_center, double *node_half, double *node_mass, Vec3 *node_com,
    int64_t *node_first_child, int64_t *node_n_children, int64_t *node_body_start,
    int64_t *node_body_count, int64_t *node_next, int64_t *node_level,
    Vec3 origin, double size, int64_t n_bodies)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    node_center[0].x = origin.x + 0.5 * size;
    node_center[0].y = origin.y + 0.5 * size;
    node_center[0].z = origin.z + 0.5 * size;
    node_half[0] = 0.5 * size;
    node_mass[0] = 0.0;
    node_com[0].x = 0.0; node_com[0].y = 0.0; node_com[0].z = 0.0;
    node_first_child[0] = -1;
    node_n_children[0] = 0;
    node_body_start[0] = 0;
    node_body_count[0] = n_bodies;
    node_next[0] = -1;
    node_level[0] = 0;
}

/* Masa y centro de masa bottom-up para un nivel. Hojas: suman partículas; internos: suman hijos. */
__global__ void mass_com_kernel(DeviceTree tree, const Vec3 *pos, const double *mass,
    int64_t level_start, int64_t level_end)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t node = level_start + tid;
    if (node >= level_end) return;

    double total = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
    if (tree.node_n_children[node] == 0) {
        int64_t count = tree.node_body_count[node];
        if (count == 0) return; /* pseudo-hoja del LET: conserva masa/com ya puestos */
        int64_t start = tree.node_body_start[node];
        for (int64_t b = start; b < start + count; b++) {
            double m = mass[b];
            total += m;
            mx += m * pos[b].x;
            my += m * pos[b].y;
            mz += m * pos[b].z;
        }
    } else {
        int64_t first = tree.node_first_child[node];
        int64_t n_children = tree.node_n_children[node];
        for (int64_t c = first; c < first + n_children; c++) {
            double m = tree.node_mass[c];
            total += m;
            mx += m * tree.node_com[c].x;
            my += m * tree.node_com[c].y;
            mz += m * tree.node_com[c].z;
        }
    }
    tree.node_mass[node] = total;
    if (total > 0.0) {
        tree.node_com[node].x = mx / total;
        tree.node_com[node].y = my / total;
        tree.node_com[node].z = mz / total;
    } else {
        tree.node_com[node] = tree.node_center[node];
    }
}

static inline int64_t div_up_i64(int64_t a, int64_t b) { return (a + b - 1) / b; }

/* Crecimiento de capacidad: reserva un buffer nuevo, copia los n válidos de device a device y
 * libera el viejo. Los índices [0, n) no cambian, así que first_child ya asignado sigue sirviendo. */
static void grow_v3(Vec3 **slot, int64_t new_capacity, int64_t n)
{
    Vec3 *fresh = NULL;
    CUDA_CHECK(cudaMalloc((void **)&fresh, (size_t)new_capacity * sizeof(Vec3)));
    CUDA_CHECK(cudaMemcpy(fresh, *slot, (size_t)n * sizeof(Vec3), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(*slot));
    *slot = fresh;
}

static void grow_f64(double **slot, int64_t new_capacity, int64_t n)
{
    double *fresh = NULL;
    CUDA_CHECK(cudaMalloc((void **)&fresh, (size_t)new_capacity * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(fresh, *slot, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(*slot));
    *slot = fresh;
}

static void grow_i64(int64_t **slot, int64_t new_capacity, int64_t n)
{
    int64_t *fresh = NULL;
    CUDA_CHECK(cudaMalloc((void **)&fresh, (size_t)new_capacity * sizeof(int64_t)));
    CUDA_CHECK(cudaMemcpy(fresh, *slot, (size_t)n * sizeof(int64_t), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(*slot));
    *slot = fresh;
}

static void grow_tree_capacity(DeviceTree *t, int64_t **d_node_level, int64_t new_capacity, int64_t n)
{
    grow_v3(&t->node_center, new_capacity, n);
    grow_f64(&t->node_half, new_capacity, n);
    grow_f64(&t->node_mass, new_capacity, n);
    grow_v3(&t->node_com, new_capacity, n);
    grow_i64(&t->node_first_child, new_capacity, n);
    grow_i64(&t->node_n_children, new_capacity, n);
    grow_i64(&t->node_body_start, new_capacity, n);
    grow_i64(&t->node_body_count, new_capacity, n);
    grow_i64(&t->node_next, new_capacity, n);
    grow_i64(d_node_level, new_capacity, n);
}

/* Construye el árbol en GPU desde códigos de Morton YA ORDENADOS (en device).
 * Reserva los 9 arreglos de DeviceTree en GPU y los llena. node_level es temporal (solo construcción).
 * Los límites de nivel se guardan en levels (para compute_mass_com_gpu). */
static void build_tree_gpu(const uint64_t *d_codes, int64_t n, Vec3 origin, double size,
                           DeviceTree *d_tree, TreeLevels *levels)
{
    int64_t capacity = 2 * n + 64;
    if (capacity < 1) capacity = 1;

    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_center, (size_t)capacity * sizeof(Vec3)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_half, (size_t)capacity * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_mass, (size_t)capacity * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_com, (size_t)capacity * sizeof(Vec3)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_first_child, (size_t)capacity * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_n_children, (size_t)capacity * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_body_start, (size_t)capacity * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_body_count, (size_t)capacity * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc((void **)&d_tree->node_next, (size_t)capacity * sizeof(int64_t)));
    int64_t *d_node_level = NULL;
    CUDA_CHECK(cudaMalloc((void **)&d_node_level, (size_t)capacity * sizeof(int64_t)));
    d_tree->n_nodes = 0;

    init_root_kernel<<<1, 1>>>(d_tree->node_center, d_tree->node_half, d_tree->node_mass, d_tree->node_com,
        d_tree->node_first_child, d_tree->node_n_children, d_tree->node_body_start,
        d_tree->node_body_count, d_tree->node_next, d_node_level, origin, size, n);
    CUDA_CHECK(cudaGetLastError());

    levels->n_levels = 0;
    int64_t level_start = 0;
    int64_t level_end = 1;
    int64_t n_nodes = 1;
    levels->starts[levels->n_levels] = level_start;
    levels->ends[levels->n_levels] = level_end;
    levels->n_levels++;

    while (level_start < level_end) {
        int64_t count_level = level_end - level_start;
        int blocks = (int)div_up_i64(count_level, BH_TREE_BLOCK);

        /* 1) contar hijos (GPU) */
        count_children_kernel<<<blocks, BH_TREE_BLOCK>>>(d_codes,
            d_tree->node_body_start, d_tree->node_body_count, d_node_level,
            d_tree->node_n_children, d_tree->node_first_child, level_start, level_end);
        CUDA_CHECK(cudaGetLastError());

        /* 2) scan en host para asignar first_child contiguo por padre (como core_c) */
        int64_t *h_n_children = (int64_t *)malloc((size_t)count_level * sizeof(int64_t));
        int64_t *h_first_child = (int64_t *)malloc((size_t)count_level * sizeof(int64_t));
        if (!h_n_children || !h_first_child) { fprintf(stderr, "Sin memoria\n"); exit(1); }
        CUDA_CHECK(cudaMemcpy(h_n_children, d_tree->node_n_children + level_start,
                              (size_t)count_level * sizeof(int64_t), cudaMemcpyDeviceToHost));
        int64_t next = n_nodes;
        for (int64_t i = 0; i < count_level; i++) {
            if (h_n_children[i] > 0) { h_first_child[i] = next; next += h_n_children[i]; }
            else { h_first_child[i] = -1; }
        }
        CUDA_CHECK(cudaMemcpy(d_tree->node_first_child + level_start, h_first_child,
                              (size_t)count_level * sizeof(int64_t), cudaMemcpyHostToDevice));
        free(h_n_children);
        free(h_first_child);

        /* PUNTO DE MODIFICACIÓN: si un nivel excede la capacidad, se reservan el doble (o next si
         * es más), se copia device→device y se libera la vieja — igual que tree_reserve en core_c.
         * Hace falta con colisiones: cada par casi coincidente forma una cadena de hasta 21 nodos
         * de un solo hijo y el árbol pasa de 2n + 64 (B: 1000 pares a 1e-9 → 18.378 nodos). */
        if (next > capacity) {
            int64_t new_capacity = 2 * capacity > next ? 2 * capacity : next;
            grow_tree_capacity(d_tree, &d_node_level, new_capacity, n_nodes);
            capacity = new_capacity;
        }
        n_nodes = next;

        /* 3) crear hijos (GPU) */
        create_children_kernel<<<blocks, BH_TREE_BLOCK>>>(d_codes,
            d_tree->node_center, d_tree->node_half, d_tree->node_mass, d_tree->node_com,
            d_tree->node_first_child, d_tree->node_n_children, d_tree->node_body_start,
            d_tree->node_body_count, d_tree->node_next, d_node_level, level_start, level_end);
        CUDA_CHECK(cudaGetLastError());

        level_start = level_end;
        level_end = n_nodes;
        if (level_start < level_end) {
            if (levels->n_levels >= BH_MAX_DEPTH + 4) {
                fprintf(stderr, "Error: demasiados niveles de árbol\n");
                exit(1);
            }
            levels->starts[levels->n_levels] = level_start;
            levels->ends[levels->n_levels] = level_end;
            levels->n_levels++;
        }
    }

    d_tree->n_nodes = n_nodes;
    CUDA_CHECK(cudaFree(d_node_level));
}

/* Calcula masa y centro de masa en GPU, bottom-up por niveles (del más profundo a la raíz). */
static void compute_mass_com_gpu(DeviceTree *d_tree, const Vec3 *d_pos, const double *d_mass,
                                 const TreeLevels *levels)
{
    for (int li = levels->n_levels - 1; li >= 0; li--) {
        int64_t ls = levels->starts[li];
        int64_t le = levels->ends[li];
        int64_t count_level = le - ls;
        if (count_level <= 0) continue;
        int blocks = (int)div_up_i64(count_level, BH_TREE_BLOCK);
        mass_com_kernel<<<blocks, BH_TREE_BLOCK>>>(*d_tree, d_pos, d_mass, ls, le);
        CUDA_CHECK(cudaGetLastError());
    }
}

#endif
