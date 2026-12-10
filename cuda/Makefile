# Versión CUDA: barnes_hut.cu (nvcc) + core_c (gcc). Mismo Makefile en local y en Colab.
#   make -C cuda            ->  cuda/bh
#   make -C cuda ARCH=sm_75 (T4 y GTX 1650 son Turing, sm_75)

NVCC = nvcc
CC = gcc
ARCH ?= sm_75
NVCCFLAGS ?= -O2 -arch=$(ARCH) -lineinfo
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -fopenmp
# core_c/traverse.c usa OpenMP (bh_compute_accelerations_omp): hay que enlazar con -fopenmp.
LDFLAGS ?= -Xcompiler -fopenmp -lm

CORE_OBJS = ../core_c/morton.o ../core_c/tree.o ../core_c/traverse.o ../core_c/integrate.o ../core_c/io.o
CORE_HEADERS = $(wildcard ../core_c/*.h)
CUDA_HEADERS = $(wildcard *.cuh)

.PHONY: all clean experimento

all: bh

# Experimento de asignación de partículas a warps (no lo usa verify.py).
experimento: experimento_warps

experimento_warps: experimento_warps.cu $(CUDA_HEADERS) $(CORE_HEADERS) $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ experimento_warps.cu $(CORE_OBJS) $(LDFLAGS)

bh: barnes_hut.cu $(CUDA_HEADERS) $(CORE_HEADERS) $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ barnes_hut.cu $(CORE_OBJS) $(LDFLAGS)

../core_c/%.o: ../core_c/%.c $(CORE_HEADERS)
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f bh experimento_warps $(CORE_OBJS)
