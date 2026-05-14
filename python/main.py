from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# --- ONEMLI DETAY: NESTED PARALLELISM (IC ICE PARALELLIK) ENGELLEYICI ---
# NumPy arka planda OpenBLAS, MKL gibi cok hizli C/Fortran kutuphaneleri kullanir.
# Eger biz MPI ile 4 process acarsak ve NumPy da kendi kendine 4 thread acarsa,
# 4x4 = 16 is parcacigi ayni anda islemciyi yorar (Context Switch darbogazi).
# Bunu onlemek icin NumPy'in kendi thread'lerini 1 ile sinirlandiriyoruz.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

for env_var in THREAD_ENV_VARS:
    os.environ.setdefault(env_var, "1")

from mpi4py import MPI
import numpy as np


def parse_args() -> argparse.Namespace:
    # Terminalden girilen ayarlari okur
    parser = argparse.ArgumentParser(
        description="MPI ile paralel kare matris-matris carpimi: C = A x B"
    )
    parser.add_argument("--a", type=Path, default=Path("a.txt"), help="A matrisi dosyasi")
    parser.add_argument("--b", type=Path, default=Path("b.txt"), help="B matrisi dosyasi")
    parser.add_argument("--output", type=Path, default=Path("c.txt"), help="Sonuc C matrisi dosyasi")
    parser.add_argument("--no-output", action="store_true", help="I/O darbogazini onlemek icin sonuc yazmayi atlar")
    parser.add_argument("--verify", action="store_true", help="Rank 0 uzerinde dogruluk testi yapar")
    parser.add_argument("--benchmark", action="store_true", help="Python scriptinin verileri okuyabilmesi icin JSON basar")
    return parser.parse_args()


def read_matrix(path: Path) -> np.ndarray:
    # Dosyadan matrisi okuyan fonksiyon (Sadece Rank 0 cagiracak)
    if not path.exists():
        raise FileNotFoundError(f"{path} bulunamadi")

    rows: list[tuple[int, str]] = []
    with path.open("r", encoding="utf-8") as matrix_file:
        for line_number, line in enumerate(matrix_file, start=1):
            stripped = line.strip()
            if stripped:
                rows.append((line_number, stripped))

    if not rows:
        raise ValueError(f"{path} bos dosya")

    # Dosyanin ilk satiri matrisin N boyutunu verir (Orn: 512)
    header_number, header = rows[0]
    header_tokens = header.split()
    if len(header_tokens) != 1:
        raise ValueError(f"{path}:{header_number} ilk satir yalnizca N degerini icermelidir")

    n = int(header_tokens[0])
    data_rows = rows[1:]

    # Kalan satirlardaki sayilari tek tek float'a cevirip 1D (tek boyutlu) listeye ekliyoruz
    values: list[float] = []
    for line_number, text in data_rows:
        tokens = text.split()
        for token in tokens:
            values.append(float(token))

    # MPI, verilerin bellekte ardisik (contiguous) olmasini ister.
    # Bu yuzden 1D listemizi N x N'lik bir NumPy dizisine (C-contiguous) ceviriyoruz.
    return np.ascontiguousarray(np.array(values, dtype=np.float64).reshape((n, n)))


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    # Hesaplanan C matrisini dosyaya yazdirir
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        output_file.write(f"{matrix.shape[0]}\n")
        np.savetxt(output_file, matrix, fmt="%.10g")


def build_row_distribution(n: int, process_count: int) -> tuple[list[int], list[int], list[int]]:
    # Matris satirlarini process'lere adilce dagitmak icin hesaplamalar yapar.
    # Eger N, process sayisina tam bolunmezse kalan satirlari ilk process'lere 1'er 1'er dagitir.
    base_rows, extra_rows = divmod(n, process_count)
    rows_per_rank = [
        base_rows + (1 if rank < extra_rows else 0) for rank in range(process_count)
    ]

    # Her process'e gidecek eleman sayisi (satir sayisi * N)
    send_counts = [row_count * n for row_count in rows_per_rank]
    
    # Ana dizide dagitimin (veya toplamanin) kacinci index'ten baslayacagini tutar
    displacements = [0]
    for count in send_counts[:-1]:
        displacements.append(displacements[-1] + count)

    return rows_per_rank, send_counts, displacements


def main() -> int:
    args = parse_args()
    
    # MPI ortamini baslat
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()       # Su anki iscinin numarasi (0, 1, 2...)
    process_count = comm.Get_size() # Toplam isci sayisi

    matrix_a: np.ndarray | None = None
    matrix_b: np.ndarray | None = None
    matrix_n = 0
    read_error: str | None = None

    # Tum process'leri ayni hizada beklet ve kronometreyi baslat
    comm.Barrier()
    total_start = MPI.Wtime()

    # Disk okuma (I/O) islemleri pahalidir.
    # Herkesin ayni dosyayi okumasi yerine sadece Rank 0 okur ve digerlerine dagitir.
    if rank == 0:
        try:
            matrix_a = read_matrix(args.a)
            matrix_b = read_matrix(args.b)
            matrix_n = matrix_a.shape[0]
        except Exception as exc:
            read_error = str(exc)

    # Dosya okunurken hata ciktiysa tum process'lere haberi ucur ve programi kes
    read_error = comm.bcast(read_error, root=0)
    if read_error is not None:
        if rank == 0:
            print(f"HATA: {read_error}", file=sys.stderr)
        comm.Abort(1)
        return 1

    # N boyutunu ogrenen Rank 0, bunu tum iscilere bagirarak soyler (Broadcast)
    matrix_n = comm.bcast(matrix_n, root=0)
    
    # Herkes payina dusen satir sayisini ogrenir
    rows_per_rank, send_counts, displacements = build_row_distribution(
        matrix_n, process_count
    )
    local_row_count = rows_per_rank[rank]

    # Rank 0 zaten okudugu icin matrix_b dolu. Diger isciler matrix_b icin bos yer acar.
    if rank != 0:
        matrix_b = np.empty((matrix_n, matrix_n), dtype=np.float64)

    # B matrisinin TAMAMI (satir sutun ayirmadan) tum iscilere kopyalanir.
    # Cunku her satir, B'nin butun sutunlariyla carpilmak zorundadir.
    comm.Bcast([matrix_b, MPI.DOUBLE], root=0)

    # Isciler A matrisinden sadece kendi paylarina dusen satirlari tutacak bos bir yer acar
    local_a = np.empty((local_row_count, matrix_n), dtype=np.float64)
    
    # Scatterv: Rank 0'in elindeki A matrisi, onceden hesaplanan displacements ve 
    # send_counts haritasina gore parcalanir ve iscilere (local_a) yollanir.
    scatter_source = [matrix_a, send_counts, displacements, MPI.DOUBLE] if rank == 0 else None
    comm.Scatterv(scatter_source, [local_a, MPI.DOUBLE], root=0)

    # Dagitim (Iletisim) bitti. Saf matematik islemi basliyor!
    comm.Barrier()
    compute_start = MPI.Wtime()
    
    # Yerel parcalarin carpimi (Matrisin kucuk bir parcasi hesaplandi)
    local_c = local_a @ matrix_b
    
    compute_elapsed = MPI.Wtime() - compute_start

    # Iscilerin elindeki sonuc parcalari (local_c), tekrar Rank 0'in elindeki devasa matrix_c'de toplanacak
    matrix_c = np.empty((matrix_n, matrix_n), dtype=np.float64) if rank == 0 else None
    gather_target = [matrix_c, send_counts, displacements, MPI.DOUBLE] if rank == 0 else None
    
    # Gatherv: Tipti Scatterv'nin tersi gibi, parcalari displacements'a gore yerine oturtur
    comm.Gatherv([local_c, MPI.DOUBLE], gather_target, root=0)

    total_elapsed = MPI.Wtime() - total_start
    
    # Sureleri kiyasla: Hangi process daha cok beklediyse (darbogaz) onun suresini gercek sure kabul et
    max_total_elapsed = comm.reduce(total_elapsed, op=MPI.MAX, root=0)
    max_compute_elapsed = comm.reduce(compute_elapsed, op=MPI.MAX, root=0)

    # Isci process'lerin is bitti, programdan cikabilirler
    if rank != 0:
        return 0

    # --- BURADAN ASAGISI SADECE RANK 0 (MASTER) ICIN ---

    verified: bool | None = None
    if args.verify:
        assert matrix_a is not None and matrix_b is not None and matrix_c is not None
        # Sonuclari garantilemek icin Rank 0, paralel parcayi bir de kendi tek basina (seri) carpar
        verified = bool(np.allclose(matrix_c, matrix_a @ matrix_b))
        if not verified:
            print("HATA: Dogrulama basarisiz; paralel sonuc seri sonuc ile ayni degil.", file=sys.stderr)
            return 2

    if not args.no_output:
        assert matrix_c is not None
        write_matrix(args.output, matrix_c)

    # Sonuclari ekrana basma kismi (Sik konsol tasarimi)
    result = {
        "language": "Python",
        "matrix_size": matrix_n,
        "processes": process_count,
        "parallel_time_seconds": max_total_elapsed,
        "compute_time_seconds": max_compute_elapsed,
        "rows_per_process": rows_per_rank,
        "output_written": not args.no_output,
        "verified": verified,
    }

    if args.benchmark:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print("\n" + "="*50)
        print(">>> MPI PARALEL MATRIS CARPIMI SONUCLARI <<<")
        print("="*50)
        print(f"[-] Matris Boyutu (N)        : {matrix_n} x {matrix_n}")
        print(f"[-] Kullanilan Process (P)   : {process_count}")
        print(f"[-] Toplam Paralel Sure (T_p): {max_total_elapsed:.6f} saniye")
        print(f"    |-- (Iletisim + Hesaplama suresinin tamami)")
        print(f"[-] Sadece Hesaplama Suresi  : {max_compute_elapsed:.6f} saniye")
        print(f"    |-- (Iletisim maliyetleri haric saf matematik)")
        
        if verified is not None:
            durum = "[BASARILI] Sonuclar tamamen eslesti" if verified else "[BASARISIZ] Hatali hesaplama!"
            print(f"[-] Dogrulama Testi          : {durum}")
            
        if not args.no_output:
            print(f"[-] Sonuc Dosyasi            : {args.output.absolute()}")
        print("="*50 + "\n")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())