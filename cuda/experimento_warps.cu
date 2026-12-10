/* Experimento: ¿cuánto importa asignar partículas a warps en orden de Morton?
 *
 * Mismo árbol (core_c, en CPU) y mismas partículas; solo cambia qué partícula calcula cada hilo:
 *   morton      el hilo t calcula la partícula t: un warp = 32 vecinas en el espacio (lo de barnes_hut.cu)
 *   intercalada el warp w toma las partículas w, w + W, w + 2W... (W = número de warps): 32 lejanas
 *   aleatoria   permutación al azar con semilla fija
 * Mide el tiempo SOLO del kernel (cudaEvent, mediana de REPS) y la eficiencia de warp, calculada con el
 * costo por partícula: Σ interacciones / (32 · Σ_warps máx interacciones del warp). Un warp avanza al
 * ritmo de su hilo más largo, así que es la fracción del trabajo del warp que es útil.
 * Comprueba además que las aceleraciones son idénticas con las tres asignaciones.
 *
 * Uso: make -C cuda experimento && ./cuda/experimento_warps ARCHIVO [theta] [csv_salida]
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

#include "device_tree.cuh"
#include "traverse_gpu.cuh"

extern "C" {
#include "../core_c/io.h"
#include "../core_c/morton.h"
}

#define REPS 7               /* repeticiones de cada kernel; se reporta la mediana */
#define WARP 32

/* Igual que accelerations_kernel, pero la partícula de cada hilo viene de un arreglo: order[t]. */
__global__ void accelerations_order_kernel(DeviceTree tree, const Vec3 *pos, const double *mass, int64_t n,
                                           const int64_t *order, double theta, double eps,
                                           Vec3 *acc, int64_t *cost)
{
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int64_t i = order[t];
    double ax = 0.0, ay = 0.0, az = 0.0;
    cost[i] = accel_one(tree, pos, mass, pos[i].x, pos[i].y, pos[i].z, theta, eps * eps, &ax, &ay, &az);
    acc[i].x = ax;
    acc[i].y = ay;
    acc[i].z = az;
}

/* Asignación hilo -> partícula (las partículas ya están en orden de Morton). */
static std::vector<int64_t> make_order(const char *name, int64_t n)
{
    std::vector<int64_t> order;
    if (strcmp(name, "morton") == 0) {
        for (int64_t t = 0; t < n; t++) order.push_back(t);
    } else if (strcmp(name, "intercalada") == 0) {
        int64_t warps = (n + WARP - 1) / WARP;
        for (int64_t t = 0; t < WARP * warps; t++) {          /* hilo t del warp t / 32, carril t % 32 */
            int64_t i = (t % WARP) * warps + t / WARP;         /* carriles separados por `warps` posiciones */
            if (i < n) order.push_back(i);                     /* con n no múltiplo de 32 sobran algunos */
        }
    } else {                                                   /* "aleatoria" */
        for (int64_t t = 0; t < n; t++) order.push_back(t);
        std::mt19937_64 rng(42);
        std::shuffle(order.begin(), order.end(), rng);
    }
    return order;
}

/* Σ costo / (32 · Σ máximo por warp), con los warps que forma `order` (32 hilos consecutivos). */
static double warp_efficiency(const std::vector<int64_t> &order, const int64_t *cost)
{
    double useful = 0.0, paid = 0.0;
    int64_t n = (int64_t)order.size();
    for (int64_t w = 0; w < n; w += WARP) {
        int64_t longest = 0;
        for (int64_t t = w; t < std::min(w + WARP, n); t++) {
            useful += (double)cost[order[t]];
            longest = std::max(longest, cost[order[t]]);
        }
        paid += (double)WARP * (double)longest;
    }
    return useful / paid;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Uso: experimento_warps ARCHIVO [theta] [csv_salida]\n");
        return 1;
    }
    double theta = argc > 2 ? atof(argv[2]) : 0.5, eps = 1e-3;
    const char *csv = argc > 3 ? argv[3] : NULL;

    /* Partículas en orden de Morton y árbol en CPU (igual que sim_forces de barnes_hut.cu). */
    Vec3 *pos, *vel;
    double *mass;
    int64_t n;
    if (bh_read_input(argv[1], &pos, &vel, &mass, &n) != 0) return 1;
    Vec3 lo, hi, origin;
    double size;
    bh_local_bounds(pos, n, &lo, &hi);
    bh_cube_from_bounds(&lo, &hi, &origin, &size);
    std::vector<uint64_t> codes(n), codes_sorted(n);
    std::vector<int64_t> perm(n);
    std::vector<Vec3> pos_sorted(n);
    std::vector<double> mass_sorted(n);
    bh_morton_codes(pos, n, origin, size, codes.data());
    bh_morton_order(codes.data(), n, perm.data());
    for (int64_t i = 0; i < n; i++) {
        pos_sorted[i] = pos[perm[i]];
        mass_sorted[i] = mass[perm[i]];
        codes_sorted[i] = codes[perm[i]];
    }
    Tree tree = {};
    if (bh_build_tree(codes_sorted.data(), n, origin, size, &tree) != 0) return 1;
    bh_compute_mass_com(&tree, pos_sorted.data(), mass_sorted.data());

    DeviceTree d_tree;
    tree_to_device(&tree, &d_tree);
    Vec3 *d_pos = copy_to_device(pos_sorted.data(), n);
    double *d_mass = copy_to_device(mass_sorted.data(), n);
    Vec3 *d_acc;
    int64_t *d_cost;
    CUDA_CHECK(cudaMalloc((void **)&d_acc, (size_t)n * sizeof(Vec3)));
    CUDA_CHECK(cudaMalloc((void **)&d_cost, (size_t)n * sizeof(int64_t)));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const char *names[3] = {"morton", "intercalada", "aleatoria"};
    std::vector<Vec3> acc_ref(n), acc(n);
    std::vector<int64_t> cost(n);
    double time_ref = 0.0;
    FILE *out = csv ? fopen(csv, "a") : NULL;
    printf("%s, N = %lld, theta = %g, %d repeticiones (mediana)\n", prop.name, (long long)n, theta, REPS);
    printf("%-12s %12s %10s %16s %12s\n", "asignación", "kernel (ms)", "vs morton", "eficiencia warp", "acc iguales");
    for (int v = 0; v < 3; v++) {
        std::vector<int64_t> order = make_order(names[v], n);
        int64_t *d_order = copy_to_device(order.data(), n);
        unsigned int blocks = (unsigned int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        std::vector<float> ms(REPS + 1);
        for (int r = 0; r <= REPS; r++) {                      /* r = 0: calentamiento, no se cuenta */
            CUDA_CHECK(cudaEventRecord(start));
            accelerations_order_kernel<<<blocks, BLOCK_SIZE>>>(d_tree, d_pos, d_mass, n, d_order, theta, eps,
                                                               d_acc, d_cost);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&ms[r], start, stop));
        }
        std::sort(ms.begin() + 1, ms.end());
        double median = ms[1 + REPS / 2];
        CUDA_CHECK(cudaMemcpy(acc.data(), d_acc, (size_t)n * sizeof(Vec3), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cost.data(), d_cost, (size_t)n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        if (v == 0) {
            acc_ref = acc;
            time_ref = median;
        }
        bool same = memcmp(acc.data(), acc_ref.data(), (size_t)n * sizeof(Vec3)) == 0;
        double eff = warp_efficiency(order, cost.data());
        printf("%-12s %12.2f %9.2fx %15.1f%% %12s\n", names[v], median, median / time_ref, 100.0 * eff,
               same ? "sí" : "NO");
        if (out) {
            fprintf(out, "%s,%s,%lld,%g,%s,%.4f,%.4f\n", prop.name, argv[1], (long long)n, theta, names[v],
                    median, eff);
        }
        CUDA_CHECK(cudaFree(d_order));
    }
    if (out) fclose(out);

    tree_free_device(&d_tree);
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_mass));
    CUDA_CHECK(cudaFree(d_acc));
    CUDA_CHECK(cudaFree(d_cost));
    bh_tree_free(&tree);
    free(pos); free(vel); free(mass);
    return 0;
}
