"""Gráficas del informe a partir de los CSV de tools/bench.py.

Uso:
    python tools/plot.py                         # N = 200000, plummer, salida en results/
    python tools/plot.py --n 20000 --nucleos 4 --hilos 8

Genera dos PNG:
  escalado_<tipo>_<N>.png   tiempo total y speedup T(1)/T(P) contra P, una línea por versión y variante,
                            con la recta ideal y marcas en el número de núcleos físicos y de hilos.
  fases_<tipo>_<N>.png      desglose del tiempo por fase con P = 1 y con P = --p-desglose, para ver qué
                            fase no escala (fracción secuencial, comunicación).

Cada punto es la mediana de las repeticiones, igual que el resumen de bench.py. El total es la fila
"total" del CSV (en MPI es la suma de los máximos por fase, así que sobreestima un poco; ver bench.py).
"""
import argparse
import csv
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")           # sin ventana: solo escribe el PNG
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# PUNTO DE MODIFICACIÓN: qué series se grafican, con qué nombre y en qué orden. (archivo, variante, nombre)
SERIES = [
    ("bench_mp_{tipo}.csv", "--strategy shared", "mp shared"),
    ("bench_mp_{tipo}.csv", "--strategy local", "mp local"),
    ("bench_omp_{tipo}.csv", "", "OpenMP"),
    ("bench_mpi_{tipo}.csv", "--partition morton", "MPI Morton"),
    ("bench_mpi_{tipo}.csv", "--partition orb", "MPI ORB"),
]
# Colores en orden fijo (paleta categórica validada) y un marcador distinto por serie, para que la
# identidad no dependa solo del color (daltonismo, impresión en blanco y negro).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
PHASES = ["ordenamiento", "arbol", "recorrido", "integracion", "comunicacion"]

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"


def read_medians(path, variant, n):
    """{P: {fase: mediana de segundos}} de una variante y un N. Vacío si el archivo no existe."""
    if not os.path.exists(path):
        print(f"Aviso: no existe {path}; se omite")
        return {}
    samples = defaultdict(list)          # (P, fase) -> segundos de cada repetición
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["variante"] == variant and int(row["N"]) == n:
                samples[(int(row["P"]), row["fase"])].append(float(row["segundos"]))
    medians = defaultdict(dict)
    for (p, phase), values in samples.items():
        medians[p][phase] = statistics.median(values)
    return dict(medians)


def thousands(n):
    """200000 -> '200.000' (separador de miles en español)."""
    return f"{n:,}".replace(",", ".")


def style_axis(ax, title, ylabel, title_pad=6):
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=title_pad)
    ax.set_xlabel("P (procesos o hilos)", color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY)


def mark_cores(ax, cores, threads):
    """Líneas verticales en el número de núcleos físicos y de hilos de la máquina."""
    # Etiquetas abajo: arriba chocan con la recta ideal del speedup
    for x, label in ((cores, f" {cores} núcleos"), (threads, f" {threads} hilos")):
        ax.axvline(x, color=INK_SECONDARY, linewidth=0.8, linestyle=":")
        ax.text(x, 0.02, label, transform=ax.get_xaxis_transform(), va="bottom", fontsize=8,
                color=INK_SECONDARY)


def plot_scaling(data, args, out_path):
    fig, (ax_time, ax_speedup) = plt.subplots(1, 2, figsize=(10, 4))
    max_p = 1
    all_procs = set()
    end_labels = []       # [y, x, nombre] del último punto de cada serie de speedup
    series_procs = {}     # nombre -> P medidos
    for i, (name, medians) in enumerate(data):
        procs = sorted(p for p in medians if "total" in medians[p])
        if 1 not in procs:
            print(f"Aviso: {name} no tiene P = 1; no se puede calcular el speedup")
            continue
        total = [medians[p]["total"] for p in procs]
        speedup = [medians[1]["total"] / t for t in total]
        max_p = max(max_p, procs[-1])
        all_procs.update(procs)
        style = dict(color=COLORS[i], marker=MARKERS[i], linewidth=2, markersize=6)
        ax_time.plot(procs, total, label=name, **style)
        ax_speedup.plot(procs, speedup, **style)
        end_labels.append([speedup[-1], procs[-1], name])
        series_procs[name] = set(procs)

    y_top = max(args.hilos, 4) + 1        # sin tope, la recta ideal hasta 16 aplasta las curvas
    ax_speedup.set_ylim(0, y_top)
    ax_speedup.plot([1, max_p], [1, max_p], color=INK_SECONDARY, linewidth=1, linestyle="--")
    ax_speedup.text(0.7 * y_top, 0.7 * y_top, "ideal ", fontsize=8, color=INK_SECONDARY, ha="right")
    label_series_ends(ax_speedup, end_labels, min_gap=0.04 * y_top)
    for ax in (ax_time, ax_speedup):
        mark_cores(ax, args.nucleos, args.hilos)
        ax.set_xlim(0, max_p + 3)
        ax.set_xticks(sorted(all_procs))      # solo los P medidos
    style_axis(ax_time, f"Tiempo total, {args.tipo}, N = {thousands(args.n)}", "segundos (mediana)")
    style_axis(ax_speedup, "Speedup T(1) / T(P)", "speedup")
    ax_time.set_ylim(bottom=0)
    # Leyenda en una fila sobre las dos gráficas: dentro de un eje termina tapando algún punto
    fig.legend(*ax_time.get_legend_handles_labels(), loc="upper center", ncol=len(data), frameon=False,
               fontsize=8, labelcolor=INK)

    # Pie de figura: qué series no tienen todos los P (su línea une los puntos vecinos)
    notes = []
    for p in sorted(all_procs):
        missing = [name for name, procs in series_procs.items() if p not in procs]
        if missing:
            notes.append(f"sin P = {p}: {', '.join(missing)}")
    bottom = 0.0
    if notes:
        fig.text(0.01, 0.01, "Las líneas unen solo los P medidos; " + "; ".join(notes) + ".",
                 fontsize=8, color=INK_SECONDARY)
        bottom = 0.05
    fig.tight_layout(rect=(0, bottom, 1, 0.93))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Escrito {out_path}")


def label_series_ends(ax, end_labels, min_gap):
    """Nombre de cada serie a la derecha de su último punto. Si dos quedan más cerca que min_gap en y,
    se separan hacia arriba (de abajo hacia arriba), para que no se monten."""
    end_labels.sort()
    for k in range(1, len(end_labels)):
        if end_labels[k][0] - end_labels[k - 1][0] < min_gap:
            end_labels[k][0] = end_labels[k - 1][0] + min_gap
    for y, x, name in end_labels:
        ax.text(x + 0.5, y, name, va="center", fontsize=8, color=INK)


def plot_phases(data, args, out_path):
    """Barras horizontales apiladas: una barra por versión y P, segmentada por fase."""
    labels, rows, totals = [], [], []
    for name, medians in data:
        for p in (1, args.p_desglose):
            if p in medians:
                labels.append(f"{name}, P = {p}")
                rows.append([medians[p].get(phase, 0.0) for phase in PHASES])
                totals.append(medians[p]["total"])

    fig, ax = plt.subplots(figsize=(10, 0.38 * len(labels) + 1.2))
    y = list(range(len(labels)))[::-1]   # primera serie arriba
    left = [0.0] * len(labels)
    for j, phase in enumerate(PHASES):
        widths = [row[j] for row in rows]
        ax.barh(y, widths, left=left, color=COLORS[j], height=0.7, label=phase,
                edgecolor="white", linewidth=1)   # borde blanco: separa los segmentos
        left = [a + b for a, b in zip(left, widths)]
    # El número es la mediana del total (igual que en la gráfica de escalado), no la suma de las medianas
    for yi, bar_end, total in zip(y, left, totals):
        ax.text(bar_end, yi, f" {total:.1f} s", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    style_axis(ax, f"Desglose por fase, {args.tipo}, N = {thousands(args.n)}", "", title_pad=24)
    ax.set_xlabel("segundos (mediana de cada fase)", color=INK_SECONDARY)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    ax.legend(frameon=False, fontsize=8, ncol=len(PHASES), loc="lower center", bbox_to_anchor=(0.5, 1.02),
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Escrito {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Gráficas de escalado y desglose por fase.")
    parser.add_argument("--carpeta", default=os.path.join(REPO, "results"), help="dónde están los CSV")
    parser.add_argument("--tipo", default="plummer")
    parser.add_argument("--n", type=int, default=200000)
    parser.add_argument("--p-desglose", type=int, default=8, help="P que se compara con P = 1 en el desglose")
    parser.add_argument("--nucleos", type=int, default=4, help="núcleos físicos de la máquina de medición")
    parser.add_argument("--hilos", type=int, default=8, help="hilos de hardware de la máquina de medición")
    args = parser.parse_args()

    data = []
    for file_pattern, variant, name in SERIES:
        path = os.path.join(args.carpeta, file_pattern.format(tipo=args.tipo))
        medians = read_medians(path, variant, args.n)
        if medians:
            data.append((name, medians))
    if not data:
        parser.error(f"no hay datos de {args.tipo} con N = {args.n} en {args.carpeta}")

    plot_scaling(data, args, os.path.join(args.carpeta, f"escalado_{args.tipo}_{args.n}.png"))
    plot_phases(data, args, os.path.join(args.carpeta, f"fases_{args.tipo}_{args.n}.png"))


if __name__ == "__main__":
    main()
