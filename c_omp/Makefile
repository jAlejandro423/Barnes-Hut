CC = gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -fopenmp
LDFLAGS ?= -fopenmp -lm

OBJS = ../core_c/morton.o ../core_c/tree.o ../core_c/traverse.o ../core_c/integrate.o ../core_c/io.o
HEADERS = $(wildcard ../core_c/*.h)

.PHONY: all clean

all: bh

bh: main.o $(OBJS)
	$(CC) $(CFLAGS) -o $@ main.o $(OBJS) $(LDFLAGS)

main.o: main.c $(HEADERS)
	$(CC) $(CFLAGS) -c -o $@ main.c

../core_c/%.o: ../core_c/%.c $(HEADERS)
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f bh main.o $(OBJS)
