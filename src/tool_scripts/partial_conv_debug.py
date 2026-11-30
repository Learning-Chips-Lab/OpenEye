#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np


def load_csv_matrix(path: Path) -> np.ndarray:
    """Liest eine Semikolon-separierte CSV-Matrix (ignoriert leere Trailing-Spalten)."""
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Entfernt eventuelles abschließendes Semikolon pro Zeile
            parts = [p.strip() for p in line.rstrip(";").split(";") if p.strip() != ""]
            rows.append([int(x) for x in parts])
    return np.array(rows, dtype=np.int64)


def compute_partial_conv(
    base_dir: Path,
    out_y: int,
    out_x: int,
    filters: list[int],
    ch_range: tuple[int, int],
    kr_range: tuple[int, int],
    kc_range: tuple[int, int],
    quant_params: tuple[int, int, int] | None = None,
    verbose: bool = False,
):
    iact_dir = base_dir / "iact"
    wght_dir = base_dir / "weight"

    ch_min, ch_max = ch_range
    kr_min, kr_max = kr_range
    kc_min, kc_max = kc_range

    # Vorab alle benötigten IACT-Slices laden (Shape: [C, 226, 226])
    iacts = {}
    for c in range(ch_min, ch_max + 1):
        iact_file = iact_dir / f"iact_ref_{c}.csv"
        if not iact_file.exists():
            raise FileNotFoundError(f"Datei nicht gefunden: {iact_file}")
        iacts[c] = load_csv_matrix(iact_file)

    print(f"=== Partial Conv Check für Output (y={out_y}, x={out_x}) ===")
    print(
        f"Bereiche -> Channels: [{ch_min}..{ch_max}], "
        f"Kernel-Rows (PEs): [{kr_min}..{kr_max}], "
        f"Kernel-Cols: [{kc_min}..{kc_max}]"
    )
    print("-" * 78)

    for f in filters:
        total_psum = 0
        pe_row_psums = {kr: 0 for kr in range(kr_min, kr_max + 1)}

        for c in range(ch_min, ch_max + 1):
            wght_file = wght_dir / f"wght_ref_{c}_{f}.csv"
            if not wght_file.exists():
                raise FileNotFoundError(f"Datei nicht gefunden: {wght_file}")
            w_mat = load_csv_matrix(wght_file)

            # 3x3 IACT-Patch für Output (out_y, out_x) aus der 226x226 gepaddeten Matrix
            iact_patch = iacts[c][out_y : out_y + w_mat.shape[0], out_x : out_x + w_mat.shape[1]]

            for kr in range(kr_min, kr_max + 1):
                for kc in range(kc_min, kc_max + 1):
                    ival = int(iact_patch[kr, kc])
                    wval = int(w_mat[kr, kc])
                    prod = ival * wval
                    pe_row_psums[kr] += prod
                    total_psum += prod

                    if verbose:
                        print(
                            f"  f={f:2d} | ch={c:2d} | kr={kr}, kc={kc} "
                            f"(iact[{out_y+kr},{out_x+kc}]={ival:4d} * w={wval:4d}) = {prod:7d}"
                        )

        # Ausgabe pro Filter
        pe_str = " | ".join([f"PE_row[{kr}]={pe_row_psums[kr]} (0x{pe_row_psums[kr] & 0xFFFFFFFF:08x})" for kr in pe_row_psums])
        res_line = f"Filter {f:2d} -> Gesamt-PSUM: {total_psum:8d} (0x{total_psum & 0xFFFFFFFF:08x})  ||  {pe_str}"

        if quant_params is not None:
            mant, offset, shift = quant_params
            q_val = (mant * (total_psum + offset)) >> shift
            q_u8 = q_val & 0xFF
            res_line += f"  ||  Quant(m={mant},o={offset},s={shift}) = {q_val:4d} (0x{q_u8:02x})"

        print(res_line)


def parse_range(range_str: str) -> tuple[int, int]:
    """Parst '0..3' oder '2' in ein inklusives (min, max) Tupel."""
    if ".." in range_str:
        a, b = range_str.split("..", 1)
        return int(a), int(b)
    if "-" in range_str and not range_str.startswith("-"):
        a, b = range_str.split("-", 1)
        return int(a), int(b)
    val = int(range_str)
    return val, val


def parse_list(list_str: str) -> list[int]:
    """Parst z. B. '0..3,5,7' in eine sortierte Liste von Integern."""
    result = []
    for part in list_str.split(","):
        a, b = parse_range(part.strip())
        result.extend(range(a, b + 1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Berechnet Teil-PSUMs (einzelne PEs / Channels / Kernel-Slices) aus OpenEye CSV-Referenzdaten."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("/home/lebold/work/OpenEye/test/.temp/test_fpga__data_VGG-16_xr1xc1_macs1_spen1/demo/layer_conv2d_1"),
        help="Pfad zum Layer-Verzeichnis (enthält iact/ und weight/)",
    )
    parser.add_argument("-y", "--out-y", type=int, required=True, help="Output Y-Koordinate (0..223)")
    parser.add_argument("-x", "--out-x", type=int, required=True, help="Output X-Koordinate (0..223)")
    parser.add_argument("-f", "--filters", type=str, default="0..31", help="Gesuchte Filter, z.B. '0', '0..3', '0,1,4..7'")
    parser.add_argument("-c", "--channels", type=str, default="0..15", help="Kanalbereich (inkl.), z.B. '0..1' oder '0..15'")
    parser.add_argument("--kr", type=str, default="0..2", help="Kernel-Zeilenbereich (inkl.), z.B. '0' für PE0 oder '0..2'")
    parser.add_argument("--kc", type=str, default="0..2", help="Kernel-Spaltenbereich (inkl.), z.B. '0..2'")
    parser.add_argument("--quant", type=int, nargs=3, metavar=("MANT", "OFFSET", "SHIFT"), help="Optional: Quantisierung anwenden")
    parser.add_argument("-v", "--verbose", action="store_true", help="Zeigt jeden einzelnen MAC-Schritt an")

    args = parser.parse_args()

    compute_partial_conv(
        base_dir=args.dir,
        out_y=args.out_y,
        out_x=args.out_x,
        filters=parse_list(args.filters),
        ch_range=parse_range(args.channels),
        kr_range=parse_range(args.kr),
        kc_range=parse_range(args.kc),
        quant_params=tuple(args.quant) if args.quant else None,
        verbose=args.verbose,
    )