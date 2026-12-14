import argparse
from pathlib import Path
import re
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colorblind-safe palette (Okabe-Ito)
PALETTE = {
    "dense": "#0072B2",  # Blue
    "sparse": "#E69F00",  # Orange
    "stream": "#56B4E9",  # Sky Blue
    "conv": "#009E73",  # Bluish Green
    "pool": "#CC79A7",  # Reddish Purple
    "other": "#999999",  # Gray
    "pass": "#009E73",  # Bluish Green
    "fail": "#D55E00",  # Vermilion
}

LAYER_INDEX_PATTERN = re.compile(r"^(\d+)_")


def layer_sort_key(layer_name: str):
  match = LAYER_INDEX_PATTERN.match(layer_name)
  return (int(match.group(1)), layer_name) if match else (999, layer_name)


def infer_clock_ns(df: pd.DataFrame, layers: list[str]) -> float:
  for l in layers:
    ns_col = f"{l}__Gesamtdauer_ns"
    cyc_col = f"{l}__Gesamtdauer_cycles"
    if ns_col in df.columns and cyc_col in df.columns:
      valid = df[(df[cyc_col].notna()) & (df[cyc_col] > 0)]
      if not valid.empty:
        return round(
            float(valid[ns_col].iloc[0]) / float(valid[cyc_col].iloc[0]), 4
        )
  return 10.0


def load_and_prepare(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
  df = pd.read_csv(csv_path, sep=";")

  status_cols = [c for c in df.columns if c.endswith("__Status")]
  layers = sorted(
      [c.replace("__Status", "") for c in status_cols], key=layer_sort_key
  )

  clock_ns = infer_clock_ns(df, layers)

  df["Total_Cycles"] = df[[f"{l}__Gesamtdauer_cycles" for l in layers]].sum(
      axis=1
  )
  df["Total_Time_ms"] = (
      df[[f"{l}__Gesamtdauer_ns" for l in layers]].sum(axis=1) / 1e6
  )

  # Input DMA Stream + Output Stream
  in_stream_cycles = (
      df[[f"{l}__Stream_Gesamt_ns" for l in layers]].sum(axis=1) / clock_ns
  )
  out_stream_cols = [
      f"{l}__OUTPUT_STREAM_cycles"
      for l in layers
      if f"{l}__OUTPUT_STREAM_cycles" in df.columns
  ]
  out_stream_cycles = (
      df[out_stream_cols].sum(axis=1) if out_stream_cols else 0.0
  )
  df["Stream_Cycles"] = in_stream_cycles + out_stream_cycles

  # Conv/Dense/Concat Compute (intermediate RECEIVE_PSUMS_TO_IACT + output layer WAIT_FOR_RESULTS)
  inter_conv = df[[f"{l}__RECEIVE_PSUMS_TO_IACT_cycles" for l in layers]].sum(
      axis=1
  )
  out_conv_cols = [
      f"{l}__WAIT_FOR_RESULTS_cycles"
      for l in layers
      if f"{l}__WAIT_FOR_RESULTS_cycles" in df.columns
  ]
  out_conv = df[out_conv_cols].sum(axis=1) if out_conv_cols else 0.0
  df["Conv_Compute_Cycles"] = inter_conv + out_conv

  df["Pool_Compute_Cycles"] = df[
      [f"{l}__MAXPOOLING_Gesamt_cycles" for l in layers]
  ].sum(axis=1)
  df["Other_Cycles"] = (
      df["Total_Cycles"]
      - df["Stream_Cycles"]
      - df["Conv_Compute_Cycles"]
      - df["Pool_Compute_Cycles"]
  ).clip(lower=0)

  df["Total_PEs"] = df["Cluster_Rows"] * df["Cluster_Cols"]
  df["Total_MACs"] = df["Total_PEs"] * df["MACs_pro_PE"]
  df["Config_Short"] = df.apply(
      lambda r: f"{r['Cluster_Rows']}x{r['Cluster_Cols']}_m{r['MACs_pro_PE']}",
      axis=1,
  )
  df["Config_Label"] = df.apply(
      lambda r: (
          f"{r['Cluster_Rows']}x{r['Cluster_Cols']} | m={r['MACs_pro_PE']}"
          f" ({r['Total_MACs']} MACs)"
      ),
      axis=1,
  )

  df = df.sort_values(
      by=["Total_MACs", "Cluster_Rows", "Cluster_Cols", "MACs_pro_PE", "spen_raw"]
  ).reset_index(drop=True)
  return df, layers


def plot_scaling_and_speedup(df: pd.DataFrame, out_dir: Path):
  configs = df[["Config_Label", "Total_MACs"]].drop_duplicates()
  labels = configs["Config_Label"].tolist()
  x = np.arange(len(labels))
  width = 0.38

  dense_df = df[df["spen_raw"] == 0].set_index("Config_Label").reindex(labels)
  sparse_df = df[df["spen_raw"] == 1].set_index("Config_Label").reindex(labels)

  dense_mcycles = dense_df["Total_Cycles"] / 1e6
  sparse_mcycles = sparse_df["Total_Cycles"] / 1e6
  speedup = dense_df["Total_Cycles"] / sparse_df["Total_Cycles"]

  fig, (ax1, ax2) = plt.subplots(
      2, 1, figsize=(15, 9), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True
  )

  b1 = ax1.bar(
      x - width / 2,
      dense_mcycles,
      width,
      label="Dense (spen=0)",
      color=PALETTE["dense"],
  )
  b2 = ax1.bar(
      x + width / 2,
      sparse_mcycles,
      width,
      label="Sparse (spen=1)",
      color=PALETTE["sparse"],
  )

  ax1.set_ylabel("Total End-to-End Latency [Million Cycles]", fontsize=11)
  ax1.set_title(
      f"{df['Netz'].iloc[0]}: Total Latency & Sparsity Speedup Across Hardware"
      " Configurations",
      fontsize=13,
      fontweight="bold",
  )
  ax1.grid(axis="y", linestyle="--", alpha=0.4)
  ax1.legend(frameon=True, fontsize=10)

  max_val = np.nanmax(
      [dense_mcycles.max(), sparse_mcycles.max()]
      if not sparse_mcycles.isna().all()
      else [dense_mcycles.max()]
  )
  y_offset = max_val * 0.015 if max_val > 0 else 0.1

  for bar in b1:
    h = bar.get_height()
    if np.isfinite(h) and h > 0:
      ax1.text(
          bar.get_x() + bar.get_width() / 2,
          h + y_offset,
          f"{h:.1f}",
          ha="center",
          va="bottom",
          fontsize=7.5,
          rotation=90,
          color="#1a1a1a",
      )
  for bar in b2:
    h = bar.get_height()
    if np.isfinite(h) and h > 0:
      ax1.text(
          bar.get_x() + bar.get_width() / 2,
          h + y_offset,
          f"{h:.1f}",
          ha="center",
          va="bottom",
          fontsize=7.5,
          rotation=90,
          color="#1a1a1a",
      )
  ax1.set_ylim(0, max_val * 1.18 if max_val > 0 else 1.0)

  # Bottom plot: Sparsity Speedup
  valid_sp = speedup.fillna(0.0)
  colors_sp = [
      PALETTE["pass"]
      if (np.isfinite(s) and s >= 1.0)
      else (PALETTE["fail"] if np.isfinite(s) else PALETTE["other"])
      for s in speedup
  ]
  bars_sp = ax2.bar(x, valid_sp, width=0.55, color=colors_sp)
  ax2.axhline(
      1.0,
      color="#333333",
      linestyle="--",
      linewidth=1.1,
      label="Break-even (1.00x)",
  )
  ax2.set_ylabel("Speedup\n(Dense / Sparse)", fontsize=11)

  max_sp = np.nanmax(speedup) if not speedup.isna().all() else 1.2
  min_sp = np.nanmin(speedup) if not speedup.isna().all() else 0.85
  ax2.set_ylim(min(0.85, min_sp * 0.92), max(1.15, max_sp * 1.12))
  ax2.grid(axis="y", linestyle="--", alpha=0.4)

  for bar, s in zip(bars_sp, speedup):
    if np.isfinite(s) and s > 0:
      ax2.text(
          bar.get_x() + bar.get_width() / 2,
          s + 0.015,
          f"{s:.2f}x",
          ha="center",
          va="bottom",
          fontsize=8,
          fontweight="bold",
      )

  ax2.set_xticks(x)
  ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=9.5)
  ax2.set_xlabel(
      "Hardware Configuration (Cluster_Rows x Cluster_Cols | MACs per PE)",
      fontsize=11,
  )

  plt.tight_layout()
  fig.savefig(out_dir / "01_scaling_and_speedup.png", dpi=300)
  plt.close(fig)


def plot_phase_breakdown(df: pd.DataFrame, out_dir: Path):
  configs = (
      df[["Config_Label", "Total_MACs"]]
      .drop_duplicates()["Config_Label"]
      .tolist()
  )
  x = np.arange(len(configs))
  width = 0.38

  dense_df = df[df["spen_raw"] == 0].set_index("Config_Label").reindex(configs)
  sparse_df = df[df["spen_raw"] == 1].set_index("Config_Label").reindex(configs)

  fig, ax = plt.subplots(figsize=(15, 7.5))

  for offset, sub_df, hatch in [
      (-width / 2, dense_df, ""),
      (width / 2, sparse_df, "//"),
  ]:
    stream = (sub_df["Stream_Cycles"] / 1e6).fillna(0.0)
    conv = (sub_df["Conv_Compute_Cycles"] / 1e6).fillna(0.0)
    pool = (sub_df["Pool_Compute_Cycles"] / 1e6).fillna(0.0)
    other = (sub_df["Other_Cycles"] / 1e6).fillna(0.0)

    ax.bar(
        x + offset,
        stream,
        width,
        color=PALETTE["stream"],
        edgecolor="white",
        hatch=hatch,
    )
    ax.bar(
        x + offset,
        conv,
        width,
        bottom=stream,
        color=PALETTE["conv"],
        edgecolor="white",
        hatch=hatch,
    )
    ax.bar(
        x + offset,
        pool,
        width,
        bottom=stream + conv,
        color=PALETTE["pool"],
        edgecolor="white",
        hatch=hatch,
    )
    ax.bar(
        x + offset,
        other,
        width,
        bottom=stream + conv + pool,
        color=PALETTE["other"],
        edgecolor="white",
        hatch=hatch,
    )

  legend_elements = [
      Patch(
          facecolor=PALETTE["stream"],
          label="DMA Input & Output Stream Transfer",
      ),
      Patch(
          facecolor=PALETTE["conv"],
          label="Conv / Dense Compute (incl. Output Layer)",
      ),
      Patch(facecolor=PALETTE["pool"], label="MaxPooling Compute"),
      Patch(facecolor=PALETTE["other"], label="Converter / FSM Overhead"),
      Patch(
          facecolor="#dddddd", edgecolor="black", label="Left: Dense (spen=0)"
      ),
      Patch(
          facecolor="#dddddd",
          edgecolor="black",
          hatch="//",
          label="Right: Sparse (spen=1)",
      ),
  ]
  ax.legend(handles=legend_elements, frameon=True, fontsize=9.5, ncol=2)

  ax.set_ylabel("Execution Time [Million Cycles]", fontsize=11)
  ax.set_xlabel(
      "Hardware Configuration (Cluster_Rows x Cluster_Cols | MACs per PE)",
      fontsize=11,
  )
  ax.set_title(
      f"{df['Netz'].iloc[0]}: Latency Breakdown (Stream vs. Compute vs."
      " Pooling) – Dense vs. Sparse",
      fontsize=13,
      fontweight="bold",
  )
  ax.set_xticks(x)
  ax.set_xticklabels(configs, rotation=45, ha="right", fontsize=9.5)
  ax.grid(axis="y", linestyle="--", alpha=0.4)

  plt.tight_layout()
  fig.savefig(out_dir / "02_phase_breakdown.png", dpi=300)
  plt.close(fig)


def plot_layer_breakdown(df: pd.DataFrame, layers: list[str], out_dir: Path):
  target_shorts = ["1x1_m1", "2x2_m1", "4x2_m1", "8x2_m2"]
  available = [s for s in target_shorts if s in df["Config_Short"].values]
  if not available:
    available = df["Config_Short"].unique()[:4].tolist()

  fig_width = max(15, len(layers) * 0.55)
  fig, axes = plt.subplots(
      len(available), 1, figsize=(fig_width, 3.4 * len(available)), sharex=True
  )
  if len(available) == 1:
    axes = [axes]

  x = np.arange(len(layers))
  width = 0.4

  display_layers = [
      f"{l} [out]" if idx == len(layers) - 1 else l
      for idx, l in enumerate(layers)
  ]
  tick_fontsize = 8 if len(layers) > 25 else 9

  for ax, cfg in zip(axes, available):
    sub = df[df["Config_Short"] == cfg]
    dense_sub = sub[sub["spen_raw"] == 0]
    sparse_sub = sub[sub["spen_raw"] == 1]

    if not dense_sub.empty:
      dense_row = dense_sub.iloc[0]
      d_vals = [dense_row[f"{l}__Gesamtdauer_cycles"] / 1e6 for l in layers]
      ax.bar(
          x - width / 2,
          d_vals,
          width,
          label="Dense (spen=0)",
          color=PALETTE["dense"],
      )
      macs = dense_row["Total_MACs"]
    else:
      macs = sparse_sub.iloc[0]["Total_MACs"]

    if not sparse_sub.empty:
      sparse_row = sparse_sub.iloc[0]
      s_vals = [sparse_row[f"{l}__Gesamtdauer_cycles"] / 1e6 for l in layers]
      ax.bar(
          x + width / 2,
          s_vals,
          width,
          label="Sparse (spen=1)",
          color=PALETTE["sparse"],
      )

    ax.axvspan(
        len(layers) - 1.5, len(layers) - 0.5, color="#f0f0f0", zorder=0, alpha=0.8
    )
    ax.set_title(
        f"Configuration: {cfg} ({macs} Total MACs)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax.set_ylabel("Million Cycles", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9)

  axes[-1].set_xticks(x)
  axes[-1].set_xticklabels(
      display_layers, rotation=45, ha="right", fontsize=tick_fontsize
  )
  axes[-1].set_xlabel(
      "Network Layer ([out] = Output Stream Layer, no ready signal)",
      fontsize=11,
  )
  fig.suptitle(
      f"{df['Netz'].iloc[0]}: Layer-by-Layer Latency Distribution for Selected"
      " Hardware Sizes",
      fontsize=13,
      fontweight="bold",
      y=0.995,
  )

  plt.tight_layout()
  fig.savefig(out_dir / "03_layer_breakdown.png", dpi=300)
  plt.close(fig)


def plot_status_heatmap(df: pd.DataFrame, layers: list[str], out_dir: Path):
  df_sorted = df.sort_values(
      by=["spen_raw", "Total_MACs", "Cluster_Rows", "Cluster_Cols", "MACs_pro_PE"]
  ).reset_index(drop=True)

  y_labels = df_sorted.apply(
      lambda r: f"{r['Config_Short']} | spen={r['spen_raw']}", axis=1
  ).tolist()
  display_layers = [
      f"{l} [out]" if idx == len(layers) - 1 else l
      for idx, l in enumerate(layers)
  ]

  matrix = np.zeros((len(df_sorted), len(layers)))
  for i, (_, row) in enumerate(df_sorted.iterrows()):
    for j, layer in enumerate(layers):
      st = str(row[f"{layer}__Status"]).strip().upper()
      if st == "PASS":
        matrix[i, j] = 1
      elif st == "FAIL":
        matrix[i, j] = 0
      else:
        matrix[i, j] = -1

  cmap = ListedColormap([PALETTE["other"], PALETTE["fail"], PALETTE["pass"]])

  fig_width = max(14, len(layers) * 0.5)
  fig_height = max(5, len(df_sorted) * 0.28)
  fig, ax = plt.subplots(figsize=(fig_width, fig_height))
  ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=-1, vmax=1)

  tick_fontsize = 8 if len(layers) > 25 else 9
  ax.set_xticks(np.arange(len(layers)))
  ax.set_xticklabels(
      display_layers, rotation=45, ha="right", fontsize=tick_fontsize
  )
  ax.set_yticks(np.arange(len(y_labels)))
  ax.set_yticklabels(y_labels, fontsize=8.5)

  ax.set_xticks(np.arange(-0.5, len(layers), 1), minor=True)
  ax.set_yticks(np.arange(-0.5, len(y_labels), 1), minor=True)
  ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
  ax.tick_params(which="minor", bottom=False, left=False)

  num_dense = (df_sorted["spen_raw"] == 0).sum()
  if 0 < num_dense < len(df_sorted):
    ax.axhline(num_dense - 0.5, color="black", linewidth=2.2)

  legend_patches = [
      Patch(facecolor=PALETTE["pass"], label="PASS"),
      Patch(facecolor=PALETTE["fail"], label="FAIL (Output Mismatch)"),
      Patch(facecolor=PALETTE["other"], label="INCOMPLETE / NO_LOG"),
  ]
  ax.legend(
      handles=legend_patches,
      loc="upper center",
      bbox_to_anchor=(0.5, 1.08),
      ncol=3,
      frameon=True,
  )
  ax.set_xlabel(
      "Network Layer ([out] = Output Stream Layer, no ready signal)",
      fontsize=11,
  )
  ax.set_ylabel("Hardware Configuration", fontsize=11)
  ax.set_title(
      f"{df['Netz'].iloc[0]}: Functional Verification Status per Layer and"
      " Configuration",
      fontsize=13,
      fontweight="bold",
      pad=35,
  )

  plt.tight_layout()
  fig.savefig(out_dir / "04_status_heatmap.png", dpi=300)
  plt.close(fig)


def process_csv(csv_path: Path, base_out_dir: Path):
  df, layers = load_and_prepare(csv_path)
  net_name = str(df["Netz"].iloc[0])
  safe_net = re.sub(r"[^A-Za-z0-9_.-]+", "_", net_name)
  net_out_dir = base_out_dir / safe_net
  net_out_dir.mkdir(parents=True, exist_ok=True)

  plot_scaling_and_speedup(df, net_out_dir)
  plot_phase_breakdown(df, net_out_dir)
  plot_layer_breakdown(df, layers, net_out_dir)
  plot_status_heatmap(df, layers, net_out_dir)
  print(f"[{net_name}] 4 English plots saved in: {net_out_dir}")


def main():
  script_dir = Path(__file__).resolve().parent
  parser = argparse.ArgumentParser(
      description=(
          "Visualizes extracted OpenEye simulation metrics per network."
      )
  )
  parser.add_argument(
      "--csv",
      type=Path,
      default=None,
      help=(
          "Optional path to a specific CSV (default: processes all"
          " log_summary_*.csv)."
      ),
  )
  parser.add_argument(
      "--out",
      type=Path,
      default=script_dir / "plots",
      help="Base output directory for PNG plots (default: ./plots/<Network>).",
  )
  args = parser.parse_args()

  if args.csv is not None:
    if not args.csv.is_file():
      raise FileNotFoundError(f"CSV file not found: {args.csv}")
    process_csv(args.csv, args.out)
  else:
    csv_files = sorted(script_dir.glob("log_summary_*.csv"))
    if not csv_files:
      fallback = script_dir / "log_summary.csv"
      if fallback.is_file():
        csv_files = [fallback]
      else:
        raise FileNotFoundError(f"No log_summary_*.csv found in {script_dir}")
    for csv_file in csv_files:
      process_csv(csv_file, args.out)


if __name__ == "__main__":
  main()