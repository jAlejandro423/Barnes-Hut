/* Barnes-Hut, versión CUDA.
 *
 * En cada paso: core_c ordena por Morton en la CPU; el árbol y la masa/centro de masa se construyen en
 * la CPU con core_c (--arbol cpu, por defecto) o en la GPU con tree_gpu.cuh (--arbol gpu); el kernel de
 * traverse_gpu.cuh calcula las aceleraciones (un hilo por partícula) y se traen a la CPU, donde se hace
 * el KDK. Por defecto en la CPU porque en la T4 el árbol en GPU hizo el paso ~20 % más lento.
 */
#include <getopt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include "device_tree.cuh"
#include "traverse_gpu.cuh"
#include "tree_gpu.cuh"

extern "C" {
#include "../core_c/integrate.h"
#include "../core_c/io.h"
#include "../core_c/morton.h"
}

static const char *PHASES[4] = {"ordenamiento", "arbol", "recorrido", "integracion"};
#define F_ORDER 0
#define F_TREE 1
#define F_TRAVERSE 2
#define F_INTEGRATE 3

/* CLI común a todas las versiones (CLAUDE.md raíz). --workers y --partition se aceptan y se ignoran:
 * en la GPU el paralelismo lo dan los hilos del kernel. */
typedef struct {
    const char *input;
    int steps;
    double dt;
    double theta;
    double eps;
    int workers;
    const char *partition;
    const char *dump_forces;
    const char *energy_log;
    const char *timing;
    int tree_on_gpu;                /* --arbol: 0 = cpu (core_c), 1 = gpu (tree_gpu.cuh) */
} Args;

static Args parse_args(int argc, char **argv)
{
    /* PUNTO DE MODIFICACIÓN: dónde se construye el árbol. Por defecto en la CPU: en la T4 el árbol en
     * GPU hizo el paso ~20 % más lento (un hilo por nodo deja en serie los niveles altos). */
    Args args = {"", 100, 1e-3, 0.5, 1e-3, 1, "morton", NULL, NULL, NULL, 0};
    static struct option options[] = {
        {"input", required_argument, NULL, 'i'},
        {"steps", required_argument, NULL, 's'},
        {"dt", required_argument, NULL, 'T'},
        {"theta", required_argument, NULL, 'h'},
        {"eps", required_argument, NULL, 'p'},
        {"workers", required_argument, NULL, 'w'},
        {"partition", required_argument, NULL, 'P'},
        {"dump-forces", required_argument, NULL, 'f'},
        {"energy-log", required_argument, NULL, 'n'},
        {"timing", required_argument, NULL, 'm'},
        {"arbol", required_argument, NULL, 'a'},
        {NULL, 0, NULL, 0}
    };
    opterr = 0;
    int option;
    while ((option = getopt_long(argc, argv, "", options, NULL)) != -1) {
        switch (option) {
            case 'i': args.input = optarg; break;
            case 's': args.steps = atoi(optarg); break;
            case 'T': args.dt = atof(optarg); break;
            case 'h': args.theta = atof(optarg); break;
            case 'p': args.eps = atof(optarg); break;
            case 'w': args.workers = atoi(optarg); break;
            case 'P': args.partition = optarg; break;
            case 'f': args.dump_forces = optarg; break;
            case 'n': args.energy_log = optarg; break;
            case 'm': args.timing = optarg; break;
            case 'a':
                if (strcmp(optarg, "cpu") == 0) {
                    args.tree_on_gpu = 0;
                } else if (strcmp(optarg, "gpu") == 0) {
                    args.tree_on_gpu = 1;
                } else {
                    fprintf(stderr, "--arbol debe ser cpu o gpu, no '%s'\n", optarg);
                    exit(1);
                }
                break;
            default:
                fprintf(stderr, "Opción desconocida: %s\n", argv[optind - 1]);
                exit(1);
        }
    }
    if (args.input[0] == '\0' || args.steps < 0) {
        fprintf(stderr, "Uso: bh --input ARCHIVO [--steps N] [--dt X] [--theta X] [--eps X] "
                        "[--workers P] [--partition P] [--dump-forces F] [--energy-log F] [--timing F] "
                        "[--arbol cpu|gpu]\n");
        exit(1);
    }
    return args;
}

/* Estado de la simulación. Las partículas viven en la CPU, en orden de Morton desde el
 * primer cálculo de fuerzas; orig[i] = índice de la partícula i en el archivo (para --dump-forces).
 * Los arreglos d_* son de la GPU: se reservan una vez (N no cambia) y se reutilizan en cada paso. */
typedef struct {
    int64_t n;
    Vec3 *pos, *vel, *acc;
    double *mass;
    int64_t *orig, *cost;
    Vec3 *pos_tmp, *vel_tmp;        /* para reordenar con la permutación de Morton */
    double *mass_tmp;
    int64_t *orig_tmp, *perm;
    uint64_t *codes, *codes_tmp;
    int tree_on_gpu;                /* --arbol: 0 = cpu, 1 = gpu */
    Tree tree;                      /* árbol en la CPU (core_c), solo con --arbol cpu */
    Vec3 *d_pos, *d_acc;            /* GPU */
    double *d_mass;
    int64_t *d_cost;
    uint64_t *d_codes;              /* GPU: códigos Morton (construcción árbol) */
    cudaEvent_t ev_start, ev_stop;  /* para medir en la GPU (cudaEvent), creados una vez */
} Sim;

static void *host_alloc(size_t bytes)
{
    void *p = malloc(bytes > 0 ? bytes : 1);
    if (p == NULL) {
        fprintf(stderr, "Sin memoria en la CPU (%zu bytes)\n", bytes);
        exit(1);
    }
    return p;
}

static void sim_alloc(Sim *sim, int64_t n)
{
    memset(sim, 0, sizeof(*sim));
    size_t nv = (size_t)n * sizeof(Vec3), nd = (size_t)n * sizeof(double), ni = (size_t)n * sizeof(int64_t);
    sim->n = n;
    sim->pos = (Vec3 *)host_alloc(nv);
    sim->vel = (Vec3 *)host_alloc(nv);
    sim->acc = (Vec3 *)host_alloc(nv);
    sim->mass = (double *)host_alloc(nd);
    sim->orig = (int64_t *)host_alloc(ni);
    sim->cost = (int64_t *)host_alloc(ni);
    sim->pos_tmp = (Vec3 *)host_alloc(nv);
    sim->vel_tmp = (Vec3 *)host_alloc(nv);
    sim->mass_tmp = (double *)host_alloc(nd);
    sim->orig_tmp = (int64_t *)host_alloc(ni);
    sim->perm = (int64_t *)host_alloc(ni);
    sim->codes = (uint64_t *)host_alloc(ni);
    sim->codes_tmp = (uint64_t *)host_alloc(ni);
    for (int64_t i = 0; i < n; i++) sim->orig[i] = i;
    CUDA_CHECK(cudaMalloc((void **)&sim->d_pos, nv));
    CUDA_CHECK(cudaMalloc((void **)&sim->d_acc, nv));
    CUDA_CHECK(cudaMalloc((void **)&sim->d_mass, nd));
    CUDA_CHECK(cudaMalloc((void **)&sim->d_cost, ni));
    CUDA_CHECK(cudaMalloc((void **)&sim->d_codes, (size_t)n * sizeof(uint64_t)));
    CUDA_CHECK(cudaEventCreate(&sim->ev_start));
    CUDA_CHECK(cudaEventCreate(&sim->ev_stop));
}

static void sim_free(Sim *sim)
{
    bh_tree_free(&sim->tree);
    free(sim->pos); free(sim->vel); free(sim->acc); free(sim->mass); free(sim->orig); free(sim->cost);
    free(sim->pos_tmp); free(sim->vel_tmp); free(sim->mass_tmp); free(sim->orig_tmp); free(sim->perm);
    free(sim->codes); free(sim->codes_tmp);
    CUDA_CHECK(cudaFree(sim->d_pos));
    CUDA_CHECK(cudaFree(sim->d_acc));
    CUDA_CHECK(cudaFree(sim->d_mass));
    CUDA_CHECK(cudaFree(sim->d_cost));
    CUDA_CHECK(cudaFree(sim->d_codes));
    CUDA_CHECK(cudaEventDestroy(sim->ev_start));
    CUDA_CHECK(cudaEventDestroy(sim->ev_stop));
    memset(sim, 0, sizeof(*sim));
}

/* Reloj de pared de la CPU, en segundos (para las fases que corren en la CPU). */
static double wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Suma a times[phase] el tiempo desde start y devuelve el instante actual (para encadenar fases). */
static double add_time(double times[4], int phase, double start)
{
    double now = wall_time();
    times[phase] += now - start;
    return now;
}

/* Ordena por Morton y reordena TODOS los arreglos de partícula con la misma permutación: si vel o orig
 * quedaran en el orden viejo, el kick mezclaría velocidades y --dump-forces saldría desordenado.
 * El cubo se recalcula en cada paso (no se asume el cubo unitario). */
static void sort_particles(Sim *sim, Vec3 *origin, double *size)
{
    Vec3 lo, hi;
    bh_local_bounds(sim->pos, sim->n, &lo, &hi);
    bh_cube_from_bounds(&lo, &hi, origin, size);
    bh_morton_codes(sim->pos, sim->n, *origin, *size, sim->codes);
    bh_morton_order(sim->codes, sim->n, sim->perm);
    for (int64_t i = 0; i < sim->n; i++) {
        int64_t j = sim->perm[i];
        sim->pos_tmp[i] = sim->pos[j];
        sim->vel_tmp[i] = sim->vel[j];
        sim->mass_tmp[i] = sim->mass[j];
        sim->orig_tmp[i] = sim->orig[j];
        sim->codes_tmp[i] = sim->codes[j];
    }
    /* intercambio de punteros: los _tmp pasan a ser los arreglos buenos, sin copiar otra vez */
    Vec3 *p = sim->pos; sim->pos = sim->pos_tmp; sim->pos_tmp = p;
    Vec3 *v = sim->vel; sim->vel = sim->vel_tmp; sim->vel_tmp = v;
    double *m = sim->mass; sim->mass = sim->mass_tmp; sim->mass_tmp = m;
    int64_t *o = sim->orig; sim->orig = sim->orig_tmp; sim->orig_tmp = o;
    uint64_t *c = sim->codes; sim->codes = sim->codes_tmp; sim->codes_tmp = c;
}

/* Fin de una fase medida con cudaEvent: ev_stop se encola detrás de todo lo que se lanzó desde
 * ev_start; la CPU espera a que la GPU llegue ahí y suma a times[phase] el tiempo de la GPU entre los dos. */
static void gpu_phase_end(Sim *sim, double times[4], int phase)
{
    CUDA_CHECK(cudaEventRecord(sim->ev_stop));
    CUDA_CHECK(cudaEventSynchronize(sim->ev_stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, sim->ev_start, sim->ev_stop));
    times[phase] += 1e-3 * ms;
}

/* --arbol cpu: árbol y masa/CM con core_c en la CPU ("arbol", reloj de pared). Después se suben el
 * árbol, pos y mass DENTRO del evento de "recorrido", como en la primera versión (etapa 1). */
static void tree_on_cpu(Sim *sim, Vec3 origin, double size, double times[4], DeviceTree *d_tree)
{
    int64_t n = sim->n;
    double t = wall_time();
    bh_tree_free(&sim->tree);                       /* el del paso anterior */
    if (bh_build_tree(sim->codes, n, origin, size, &sim->tree) != 0) {
        fprintf(stderr, "No se pudo construir el árbol\n");
        exit(1);
    }
    bh_compute_mass_com(&sim->tree, sim->pos, sim->mass);
    add_time(times, F_TREE, t);

    CUDA_CHECK(cudaEventRecord(sim->ev_start));     /* empieza "recorrido": lo cierra sim_forces */
    tree_to_device(&sim->tree, d_tree);
    CUDA_CHECK(cudaMemcpy(sim->d_pos, sim->pos, (size_t)n * sizeof(Vec3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sim->d_mass, sim->mass, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
}

/* --arbol gpu: se suben pos, mass y los códigos, y tree_gpu.cuh (de C) construye el árbol y la masa/CM
 * en la GPU. Todo eso es "arbol" (cudaEvent); "recorrido" empieza después, ya sin copias de ida. */
static void tree_on_gpu(Sim *sim, Vec3 origin, double size, double times[4], DeviceTree *d_tree)
{
    int64_t n = sim->n;
    CUDA_CHECK(cudaEventRecord(sim->ev_start));
    CUDA_CHECK(cudaMemcpy(sim->d_pos, sim->pos, (size_t)n * sizeof(Vec3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sim->d_mass, sim->mass, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sim->d_codes, sim->codes, (size_t)n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    TreeLevels levels = {};
    build_tree_gpu(sim->d_codes, n, origin, size, d_tree, &levels);
    compute_mass_com_gpu(d_tree, sim->d_pos, sim->d_mass, &levels);
    gpu_phase_end(sim, times, F_TREE);

    CUDA_CHECK(cudaEventRecord(sim->ev_start));     /* empieza "recorrido": lo cierra sim_forces */
}

/* Un cálculo de fuerzas: deja en sim->acc y sim->cost la aceleración y las interacciones de cada
 * partícula, en el orden de Morton de este paso. times[fase] acumula los segundos de cada fase.
 * Ordenamiento en la CPU (core_c); árbol en la CPU o en la GPU según --arbol (ver tree_on_cpu y
 * tree_on_gpu, que dejan abierto el evento de "recorrido"); recorrido en la GPU. "recorrido" termina
 * con las copias acc/cost de vuelta. El cudaFree del árbol no se mide. */
static void sim_forces(Sim *sim, double theta, double eps, double times[4])
{
    int64_t n = sim->n;
    double t = wall_time();
    Vec3 origin;
    double size;
    sort_particles(sim, &origin, &size);
    add_time(times, F_ORDER, t);

    DeviceTree d_tree = {};
    if (sim->tree_on_gpu) {
        tree_on_gpu(sim, origin, size, times, &d_tree);
    } else {
        tree_on_cpu(sim, origin, size, times, &d_tree);
    }
    compute_accelerations_gpu(d_tree, sim->d_pos, sim->d_mass, n, theta, eps, sim->d_acc, sim->d_cost);
    CUDA_CHECK(cudaMemcpy(sim->acc, sim->d_acc, (size_t)n * sizeof(Vec3), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sim->cost, sim->d_cost, (size_t)n * sizeof(int64_t), cudaMemcpyDeviceToHost));
    gpu_phase_end(sim, times, F_TRAVERSE);
    tree_free_device(&d_tree);
}

/* Primer cálculo de fuerzas con las primeras 64 partículas, sin medir: la primera llamada a un kernel
 * carga el módulo en la GPU y tarda mucho más que las siguientes. (El contexto de CUDA ya se creó con el
 * primer cudaMalloc de sim_alloc.) */
static void warm_up(const Sim *full, double theta, double eps)
{
    int64_t k = full->n < 64 ? full->n : 64;
    Sim small;
    sim_alloc(&small, k);
    small.tree_on_gpu = full->tree_on_gpu;          /* calienta los kernels del modo que se va a medir */
    memcpy(small.pos, full->pos, (size_t)k * sizeof(Vec3));
    memcpy(small.vel, full->vel, (size_t)k * sizeof(Vec3));
    memcpy(small.mass, full->mass, (size_t)k * sizeof(double));
    double times[4] = {0.0, 0.0, 0.0, 0.0};
    if (k > 0) sim_forces(&small, theta, eps, times);
    sim_free(&small);
}

/* Fila del --energy-log: K y U en la CPU con core_c (U es O(N²): solo para N pequeño). */
static EnergyRow energy_row(int64_t step, const Sim *sim, double eps)
{
    EnergyRow row;
    row.step = step;
    row.k = bh_kinetic_energy(sim->vel, sim->mass, sim->n);
    row.u = bh_potential_energy(sim->pos, sim->mass, sim->n, eps);
    row.e = row.k + row.u;
    return row;
}

/* CSV version,N,P,fase,segundos. P = 1: una GPU (el paralelismo está dentro del kernel). */
static void write_timing(const char *path, int64_t n, const double times[4])
{
    FILE *file = fopen(path, "w");
    if (file == NULL) {
        fprintf(stderr, "No se puede escribir %s\n", path);
        exit(1);
    }
    fprintf(file, "version,N,P,fase,segundos\n");
    for (int phase = 0; phase < 4; phase++) {
        fprintf(file, "cuda,%lld,1,%s,%.6f\n", (long long)n, PHASES[phase], times[phase]);
    }
    fclose(file);
}

int main(int argc, char **argv)
{
    Args args = parse_args(argc, argv);
    Vec3 *pos = NULL, *vel = NULL;
    double *mass = NULL;
    int64_t n = 0;
    if (bh_read_input(args.input, &pos, &vel, &mass, &n) != 0) return 1;

    /* PUNTO DE MODIFICACIÓN: con N grande no se reporta energía (U es O(N²)). Mismo tope que OpenMP. */
    if (args.energy_log && n > BH_MAX_N_ENERGY) {
        fprintf(stderr, "Aviso: N = %lld > %d; no se calcula U ni se escribe %s\n",
                (long long)n, BH_MAX_N_ENERGY, args.energy_log);
        args.energy_log = NULL;
    }

    Sim sim;
    sim_alloc(&sim, n);
    memcpy(sim.pos, pos, (size_t)n * sizeof(Vec3));
    memcpy(sim.vel, vel, (size_t)n * sizeof(Vec3));
    memcpy(sim.mass, mass, (size_t)n * sizeof(double));
    free(pos); free(vel); free(mass);
    sim.tree_on_gpu = args.tree_on_gpu;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("N = %lld, pasos = %d, dt = %g, theta = %g, eps = %g, árbol en %s, GPU = %s (%d SM)\n",
           (long long)n, args.steps, args.dt, args.theta, args.eps, args.tree_on_gpu ? "GPU" : "CPU",
           prop.name, prop.multiProcessorCount);

    warm_up(&sim, args.theta, args.eps);
    double times[4] = {0.0, 0.0, 0.0, 0.0};
    double start_total = wall_time();

    /* Paso 0: fuerzas iniciales (KDK necesita la aceleración antes del primer kick). */
    sim_forces(&sim, args.theta, args.eps, times);
    if (args.dump_forces) {                 /* acc está en orden de Morton: se devuelve al del archivo */
        Vec3 *acc_orig = (Vec3 *)host_alloc((size_t)n * sizeof(Vec3));
        for (int64_t i = 0; i < n; i++) acc_orig[sim.orig[i]] = sim.acc[i];
        bh_write_forces(args.dump_forces, acc_orig, n);
        free(acc_orig);
    }
    EnergyRow *rows = NULL;
    int64_t n_rows = 0;
    if (args.energy_log) {
        rows = (EnergyRow *)host_alloc((size_t)(args.steps + 1) * sizeof(EnergyRow));
        rows[n_rows++] = energy_row(0, &sim, args.eps);
    }

    /* Leapfrog kick-drift-kick, en la CPU con core_c. */
    double half_dt = 0.5 * args.dt;
    for (int step = 1; step <= args.steps; step++) {
        double t = wall_time();
        bh_kick(sim.vel, sim.acc, n, half_dt);      /* medio paso de velocidad con las fuerzas viejas */
        bh_drift(sim.pos, sim.vel, n, args.dt);     /* paso completo de posición */
        add_time(times, F_INTEGRATE, t);
        sim_forces(&sim, args.theta, args.eps, times);
        t = wall_time();
        bh_kick(sim.vel, sim.acc, n, half_dt);      /* medio paso con las fuerzas nuevas */
        add_time(times, F_INTEGRATE, t);
        if (args.energy_log) rows[n_rows++] = energy_row(step, &sim, args.eps);   /* no se mide */
    }
    double elapsed = wall_time() - start_total;

    if (args.energy_log) {
        bh_write_energy(args.energy_log, rows, n_rows);
        free(rows);
    }
    if (args.timing) write_timing(args.timing, n, times);

    double mean_cost = 0.0;
    int64_t max_cost = 0;
    for (int64_t i = 0; i < n; i++) {
        mean_cost += (double)sim.cost[i] / (double)n;
        if (sim.cost[i] > max_cost) max_cost = sim.cost[i];
    }
    printf("Terminado: %d pasos en %.2f s. ordenamiento %.3f s, arbol %.3f s, recorrido %.3f s, "
           "integracion %.3f s\n", args.steps, elapsed, times[0], times[1], times[2], times[3]);
    printf("Interacciones por partícula en el último paso: media %.0f, máx %lld\n",
           mean_cost, (long long)max_cost);
    sim_free(&sim);
    return 0;
}
