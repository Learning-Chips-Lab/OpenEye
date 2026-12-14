import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

FOLDER_PATTERN = re.compile(
    r"^(?P<prefix>.+?)_data_(?P<net>.+?)_xr(?P<xr>\d+)xc(?P<xc>\d+)_macs(?P<macs>\d+)_spen(?P<spen>[01])$"
)
LAYER_INDEX_PATTERN = re.compile(r"^(\d+)_")
LOG_LINE_PATTERN = re.compile(
    r"^\s*(?P<time>\d+(?:\.\d+)?)ns\s+\S+\s+\S+\s+(?P<msg>.*)$"
)
CLOCK_PATTERN = re.compile(r"Clock is\s+(\d+(?:\.\d+)?)\s*ns")
FSM_PATTERN = re.compile(r"\[FSM\]\s*->\s*(\S+)")

LAYER_METRICS = [
    "Status",
    "Gesamtdauer_ns",
    "Gesamtdauer_cycles",
    "Stream_Gesamt_ns",
    "GET_PARAMETERS_ns",
    "GET_IACT_ns",
    "GET_WGHT_ns",
    "GET_BIAS_ns",
    "GET_QUANTIZE_ns",
    "RECEIVE_PSUMS_TO_IACT_ns",
    "RECEIVE_PSUMS_TO_IACT_cycles",
    "CONVERT_IACT_ns",
    "WAIT_FOR_RESULTS_ns",
    "WAIT_FOR_RESULTS_cycles",
    "OUTPUT_STREAM_ns",
    "OUTPUT_STREAM_cycles",
    "MAXPOOLING_Gesamt_ns",
    "MAXPOOLING_Gesamt_cycles",
    "MAXPOOLING_READ_ns",
    "MAXPOOLING_SEND_ns",
    "MAXPOOLING_WAIT_ns",
]

POOLING_STATES = {"MAXPOOLING_READ", "MAXPOOLING_SEND", "MAXPOOLING_WAIT"}
CONVERTER_STATES = {"START_CONVERTER", "CONVERT_IACT", "WAIT_CYCLE"}


def layer_sort_key(layer_name: str):
  match = LAYER_INDEX_PATTERN.match(layer_name)
  if match:
    return (int(match.group(1)), layer_name)
  return (float("inf"), layer_name)


def find_runs_dir(folder_path: Path) -> Path | None:
  exact_runs = folder_path / "runs"
  if exact_runs.is_dir():
    return exact_runs
  for item in folder_path.iterdir():
    if item.is_dir() and item.name.lower() == "runs":
      return item
  return None


def parse_cocotb_log(log_path: Path) -> dict:
  """Parses timestamps and phase durations for Conv, Pooling, Concat, and Output layers."""
  if not log_path.is_file():
    return {"Status": "NO_LOG"}

  clock_ns = 10.0
  t_send_stream = None
  t_stream_sent = None
  t_ready = None
  t_results_checked = None
  t_output_stream_start = None
  passed = False
  failed = False

  fsm_transitions = []

  with open(log_path, mode="r", encoding="utf-8", errors="replace") as f:
    for line in f:
      line_match = LOG_LINE_PATTERN.match(line)
      if not line_match:
        continue

      t = float(line_match.group("time"))
      msg = line_match.group("msg").strip()

      if "Clock is" in msg:
        clk_match = CLOCK_PATTERN.search(msg)
        if clk_match:
          clock_ns = float(clk_match.group(1))

      elif msg.startswith("Send stream No."):
        t_send_stream = t

      elif msg.startswith("Stream is sent."):
        t_stream_sent = t

      elif msg.startswith("Ready signal detected."):
        t_ready = t

      elif msg.startswith("Output Stream started"):
        t_output_stream_start = t

      elif msg.startswith("Results are checked."):
        t_results_checked = t

      elif "passed" in msg and "OpenEye_FPGA_tb" in msg:
        passed = True

      elif "failed" in msg and "OpenEye_FPGA_tb" in msg:
        failed = True

      elif "[FSM] ->" in msg:
        fsm_match = FSM_PATTERN.search(msg)
        if fsm_match:
          fsm_transitions.append((t, fsm_match.group(1)))

  t_end = t_ready if t_ready is not None else t_results_checked

  def to_cycles(duration_ns: float | None) -> int | str:
    if duration_ns is not None and clock_ns > 0:
      return round(duration_ns / clock_ns)
    return ""

  def fmt_ns(val: float | None) -> float | str:
    return round(val, 2) if val is not None else ""

  if passed:
    status = "PASS"
  elif failed:
    status = "FAIL"
  elif t_end is None:
    status = "INCOMPLETE"
  else:
    status = "UNKNOWN"

  intervals = []
  if t_send_stream is not None:
    relevant_transitions = [
        (ts, st) for ts, st in fsm_transitions if ts >= t_send_stream
    ]
    for idx, (start_ts, state) in enumerate(relevant_transitions):
      if idx + 1 < len(relevant_transitions):
        end_ts = relevant_transitions[idx + 1][0]
      else:
        end_ts = t_end
      if end_ts is not None and end_ts >= start_ts:
        intervals.append((state, start_ts, end_ts))

  def state_duration(
      target_states: str | set[str],
      cap_at_stream_sent: bool = False,
      cap_at_output_start: bool = False,
  ) -> float | None:
    if isinstance(target_states, str):
      target_states = {target_states}
    durations = []
    for state, start_ts, end_ts in intervals:
      if state in target_states:
        effective_end = end_ts
        if cap_at_stream_sent and t_stream_sent is not None:
          effective_end = min(effective_end, t_stream_sent)
        if cap_at_output_start and t_output_stream_start is not None:
          effective_end = min(effective_end, t_output_stream_start)
        if effective_end >= start_ts:
          durations.append(effective_end - start_ts)
    if durations:
      return sum(durations)
    if t_end is not None:
      return 0.0
    return None

  total_ns = (
      (t_end - t_send_stream)
      if (t_end is not None and t_send_stream is not None)
      else None
  )
  stream_total_ns = (
      (t_stream_sent - t_send_stream)
      if (t_stream_sent is not None and t_send_stream is not None)
      else None
  )

  get_params_ns = None
  if t_send_stream is not None:
    after_send = [ts for ts, _ in fsm_transitions if ts > t_send_stream]
    if after_send:
      get_params_ns = after_send[0] - t_send_stream

  get_iact_ns = state_duration("GET_IACT", cap_at_stream_sent=True)
  get_wght_ns = state_duration("GET_WGHT", cap_at_stream_sent=True)
  get_bias_ns = state_duration("GET_BIAS", cap_at_stream_sent=True)
  get_quant_ns = state_duration("GET_QUANTIZE", cap_at_stream_sent=True)

  recv_psums_ns = state_duration("RECEIVE_PSUMS_TO_IACT")
  conv_iact_ns = state_duration(CONVERTER_STATES)
  wait_results_ns = state_duration(
      "WAIT_FOR_RESULTS", cap_at_output_start=True
  )

  if t_output_stream_start is not None and t_end is not None:
    post_out_fsm = [
        ts
        for ts, st in fsm_transitions
        if ts >= t_output_stream_start and st == "GET_PARAMETERS"
    ]
    out_end = post_out_fsm[0] if post_out_fsm else t_end
    output_stream_ns = max(0.0, out_end - t_output_stream_start)
  elif t_end is not None:
    output_stream_ns = 0.0
  else:
    output_stream_ns = None

  mp_read_ns = state_duration("MAXPOOLING_READ")
  mp_send_ns = state_duration("MAXPOOLING_SEND")
  mp_wait_ns = state_duration("MAXPOOLING_WAIT")

  mp_intervals = [
      (start_ts, end_ts)
      for state, start_ts, end_ts in intervals
      if state in POOLING_STATES
  ]
  if mp_intervals:
    mp_total_ns = mp_intervals[-1][1] - mp_intervals[0][0]
  elif t_end is not None:
    mp_total_ns = 0.0
  else:
    mp_total_ns = None

  return {
      "Status": status,
      "Gesamtdauer_ns": fmt_ns(total_ns),
      "Gesamtdauer_cycles": to_cycles(total_ns),
      "Stream_Gesamt_ns": fmt_ns(stream_total_ns),
      "GET_PARAMETERS_ns": fmt_ns(get_params_ns),
      "GET_IACT_ns": fmt_ns(get_iact_ns),
      "GET_WGHT_ns": fmt_ns(get_wght_ns),
      "GET_BIAS_ns": fmt_ns(get_bias_ns),
      "GET_QUANTIZE_ns": fmt_ns(get_quant_ns),
      "RECEIVE_PSUMS_TO_IACT_ns": fmt_ns(recv_psums_ns),
      "RECEIVE_PSUMS_TO_IACT_cycles": to_cycles(recv_psums_ns),
      "CONVERT_IACT_ns": fmt_ns(conv_iact_ns),
      "WAIT_FOR_RESULTS_ns": fmt_ns(wait_results_ns),
      "WAIT_FOR_RESULTS_cycles": to_cycles(wait_results_ns),
      "OUTPUT_STREAM_ns": fmt_ns(output_stream_ns),
      "OUTPUT_STREAM_cycles": to_cycles(output_stream_ns),
      "MAXPOOLING_Gesamt_ns": fmt_ns(mp_total_ns),
      "MAXPOOLING_Gesamt_cycles": to_cycles(mp_total_ns),
      "MAXPOOLING_READ_ns": fmt_ns(mp_read_ns),
      "MAXPOOLING_SEND_ns": fmt_ns(mp_send_ns),
      "MAXPOOLING_WAIT_ns": fmt_ns(mp_wait_ns),
  }


def parse_folder(folder_path: Path) -> dict | None:
  match = FOLDER_PATTERN.match(folder_path.name)
  if not match:
    return None

  data = match.groupdict()
  runs_dir = find_runs_dir(folder_path)

  layer_results = {}
  if runs_dir:
    for item in runs_dir.iterdir():
      if item.is_dir():
        log_file = item / "cocotb_sim.log"
        layer_results[item.name] = parse_cocotb_log(log_file)

  return {
      "Ordnername": folder_path.name,
      "Netz": data["net"],
      "Cluster_Rows": int(data["xr"]),
      "Cluster_Cols": int(data["xc"]),
      "MACs_pro_PE": int(data["macs"]),
      "Sparse": "Ja" if data["spen"] == "1" else "Nein",
      "spen_raw": int(data["spen"]),
      "Anzahl_Schichten": len(layer_results),
      "_layer_results": layer_results,
  }


def write_network_csv(net_name: str, entries: list[dict], out_dir: Path):
  discovered_layers = set()
  for entry in entries:
    discovered_layers.update(entry["_layer_results"].keys())

  sorted_layers = sorted(discovered_layers, key=layer_sort_key)

  base_columns = [
      "Ordnername",
      "Netz",
      "Cluster_Rows",
      "Cluster_Cols",
      "MACs_pro_PE",
      "Sparse",
      "spen_raw",
      "Anzahl_Schichten",
  ]

  dynamic_columns = [
      f"{layer}__{metric}"
      for layer in sorted_layers
      for metric in LAYER_METRICS
  ]
  fieldnames = base_columns + dynamic_columns

  csv_rows = []
  for entry in entries:
    layer_results = entry["_layer_results"]
    row = {k: v for k, v in entry.items() if k != "_layer_results"}
    for layer in sorted_layers:
      metrics_dict = layer_results.get(layer, {})
      for metric in LAYER_METRICS:
        row[f"{layer}__{metric}"] = metrics_dict.get(metric, "")
    csv_rows.append(row)

  safe_net_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", net_name)
  csv_path = out_dir / f"log_summary_{safe_net_name}.csv"

  with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter=";")
    writer.writeheader()
    writer.writerows(csv_rows)

  print(
      f"[{net_name}] {len(csv_rows)} runs | {len(sorted_layers)} layers ->"
      f" {csv_path}"
  )


def main():
  parser = argparse.ArgumentParser(
      description=(
          "Extracts simulation metrics per network into separate CSV files."
      )
  )
  parser.add_argument(
      "log_dir",
      type=Path,
      help="Root directory containing the simulation folders.",
  )
  parser.add_argument(
      "--net",
      type=str,
      default=None,
      help="Optional: extract only a specific network (e.g., SqueezeNet).",
  )
  args = parser.parse_args()

  if not args.log_dir.exists() or not args.log_dir.is_dir():
    raise NotADirectoryError(f"Invalid directory: {args.log_dir}")

  subfolders = sorted([item for item in args.log_dir.iterdir() if item.is_dir()])

  entries_by_net = defaultdict(list)
  unmatched_folders = []

  for folder in subfolders:
    parsed = parse_folder(folder)
    if parsed:
      if args.net is None or parsed["Netz"].lower() == args.net.lower():
        entries_by_net[parsed["Netz"]].append(parsed)
    else:
      unmatched_folders.append(folder.name)

  script_dir = Path(__file__).resolve().parent

  if not entries_by_net:
    print("No matching simulation folders found.")
    return

  for net_name, entries in sorted(entries_by_net.items()):
    write_network_csv(net_name, entries, script_dir)

  if unmatched_folders:
    print(f"Warning: {len(unmatched_folders)} folders did not match schema:")
    for name in unmatched_folders:
      print(f"  - {name}")


if __name__ == "__main__":
  main()