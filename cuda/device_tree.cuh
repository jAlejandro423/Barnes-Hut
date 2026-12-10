/* Árbol plano en la memoria de la GPU: interfaz entre la construcción (C) y el recorrido (B).
 *
 * DeviceTree tiene los mismos 9 arreglos que Tree de core_c (mismos nombres y tipos), pero cada puntero
 * apunta a memoria de la GPU: desde la CPU no se puede leer ni escribir a través de ellos.
 * Se pasa POR VALOR a los kernels (son 9 punteros y un entero): cada hilo recibe su copia de los
 * punteros, no de los datos.
 */
#ifndef BH_DEVICE_TREE_CUH
#define BH_DEVICE_TREE_CUH

#include <cstdio>
#include <cstdlib>

extern "C" {                    /* core_c está en C: sin esto, el enlazador busca nombres de C++ */
#include "../core_c/common.h"
#include "../core_c/tree.h"
}

/* Toda llamada a la API de CUDA devuelve un código de error que hay que revisar: si no, un fallo
 * (sin memoria, puntero inválido, kernel abortado) pasa en silencio y aparece después como basura.
 * Uso: CUDA_CHECK(cudaMalloc(&p, bytes));  después de un kernel: CUDA_CHECK(cudaGetLastError()); */
#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess) {                                                        \
            fprintf(stderr, "Error de CUDA en %s:%d: %s\n  en: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err_), #call);                                     \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)

typedef struct {
    Vec3 *node_center;          /* centro geométrico de la celda */
    double *node_half;          /* media arista */
    double *node_mass;
    Vec3 *node_com;             /* centro de masa */
    int64_t *node_first_child;  /* -1 si es hoja; los hijos son contiguos */
    int64_t *node_n_children;   /* 0 = hoja */
    int64_t *node_body_start;   /* rango [body_start, body_start + body_count) del arreglo ordenado */
    int64_t *node_body_count;
    int64_t *node_next;         /* siguiente nodo al saltarse este subárbol; -1 = fin del recorrido */
    int64_t n_nodes;
} DeviceTree;

/* Reserva count elementos en la GPU y copia ahí el arreglo host. -> puntero de la GPU.
 * Plantilla: la misma función sirve para Vec3, double e int64_t (sizeof(T) da el tamaño correcto).
 * cudaMemcpy es síncrona: cuando regresa, los datos ya están en la GPU y host se puede reutilizar. */
template <typename T>
static T *copy_to_device(const T *host, int64_t count) {
    T *dev = NULL;
    size_t bytes = (size_t)count * sizeof(T);
    CUDA_CHECK(cudaMalloc((void **)&dev, bytes));
    CUDA_CHECK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
    return dev;
}

/* Copia a la GPU los n nodos de un árbol construido en la CPU por core_c (bh_build_tree +
 * bh_compute_mass_com, que ya llama a bh_link_next). Solo se copian los n nodos usados, no capacity. */
static void tree_to_device(const Tree *host, DeviceTree *dev) {
    int64_t n = host->n;
    dev->node_center = copy_to_device(host->node_center, n);
    dev->node_half = copy_to_device(host->node_half, n);
    dev->node_mass = copy_to_device(host->node_mass, n);
    dev->node_com = copy_to_device(host->node_com, n);
    dev->node_first_child = copy_to_device(host->node_first_child, n);
    dev->node_n_children = copy_to_device(host->node_n_children, n);
    dev->node_body_start = copy_to_device(host->node_body_start, n);
    dev->node_body_count = copy_to_device(host->node_body_count, n);
    dev->node_next = copy_to_device(host->node_next, n);
    dev->n_nodes = n;
}

/* Libera los 9 arreglos de la GPU y deja los punteros en NULL (cudaFree(NULL) no hace nada, así que
 * liberar dos veces no rompe). */
static void tree_free_device(DeviceTree *dev) {
    CUDA_CHECK(cudaFree(dev->node_center));
    CUDA_CHECK(cudaFree(dev->node_half));
    CUDA_CHECK(cudaFree(dev->node_mass));
    CUDA_CHECK(cudaFree(dev->node_com));
    CUDA_CHECK(cudaFree(dev->node_first_child));
    CUDA_CHECK(cudaFree(dev->node_n_children));
    CUDA_CHECK(cudaFree(dev->node_body_start));
    CUDA_CHECK(cudaFree(dev->node_body_count));
    CUDA_CHECK(cudaFree(dev->node_next));
    *dev = DeviceTree{};        /* todos los punteros en NULL y n_nodes = 0 */
}

#endif
