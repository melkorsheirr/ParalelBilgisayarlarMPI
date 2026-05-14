from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Test edilecek varsayilan MPI process (is parcacigi) sayilari
DEFAULT_PROCESSES = [1, 2, 4, 8, 16]
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

# --- ONEMLI DETAY: NESTED PARALLELISM (IC ICE PARALELLIK) ENGELLEYICI ---
# NumPy, arka planda matris carpimlari icin OpenBLAS veya MKL gibi cok hizli 
# C/Fortran kutuphanelerini kullanir. Bu kutuphaneler kendi iclerinde multithreading yapar.
# Eger biz MPI ile donanimi P=4 parcaya bolersek ve NumPy da her process icinde 
# 4 thread acarsa, toplam 16 is parcacigi ayni anda calismaya calisir. 
# Bu durum "Oversubscription" (Asiri yuklenme) ve Context Switch darbogazi yaratir.
# Bunu onlemek icin cevre degiskenleri uzerinden NumPy'in alt kutuphanelerini 1 thread'e sabitliyoruz.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

def parse_args() -> argparse.Namespace:
    # Terminalden girilen ayarlari okumak icin argparse kullaniyoruz
    parser = argparse.ArgumentParser(description="Python MPI matris carpimi otomatik benchmark (Windows Sadeleştirilmiş)")
    parser.add_argument("--a", type=Path, default=PROJECT_ROOT / "a.txt", help="A matrisi dosyasi")
    parser.add_argument("--b", type=Path, default=PROJECT_ROOT / "b.txt", help="B matrisi dosyasi")
    parser.add_argument("--processes", type=int, nargs="+", default=DEFAULT_PROCESSES, help="Process sayilari")
    parser.add_argument("--repeat", type=int, default=1, help="Tekrar sayisi (Ortalama almak icin)")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="PDF ciktisi klasoru")
    parser.add_argument("--mpiexec", type=str, default=os.environ.get("MPIEXEC"), help="Ozel MPI calistirici yolu")
    parser.add_argument("--timeout", type=int, default=3600, help="Zaman asimi (saniye)")
    parser.add_argument("--verify", action="store_true", help="Dogrulama yapar")
    return parser.parse_args()

def unique_processes(processes: list[int]) -> list[int]:
    # Ayni process sayisinin birden fazla test edilmesini onler.
    # Ayrica Speedup formulu (S = T_1 / T_P) her zaman T_1 (Baseline) degerine 
    # ihtiyac duydugu icin, kullanici listeye eklemese bile 1 process'i zorla ekler.
    seen: set[int] = set()
    unique: list[int] = []
    for process_count in processes:
        if process_count <= 0:
            raise ValueError("Process sayilari pozitif olmalidir")
        if process_count not in seen:
            unique.append(process_count)
            seen.add(process_count)
    if 1 not in seen:
        unique.insert(0, 1)
    return unique

def thread_limited_env() -> dict[str, str]:
    # Mevcut isletim sistemi cevre degiskenlerini kopyalar ve icine
    # yukarida tanimladigimiz "1 thread" sinirlamalarini enjekte eder.
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1" # Terminal ciktilarinin gecikmesini onler
    for env_var in THREAD_ENV_VARS:
        env.setdefault(env_var, "1")
    return env

def extract_json(stdout: str) -> dict[str, Any]:
    # main.py dosyamiz calismayi bitirdiginde terminale {"parallel_time_seconds": 1.2, ...} 
    # formatinda bir ciktı basar. Bu fonksiyon o JSON metnini terminal loglarinin icinden ayiklar.
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise RuntimeError(f"MPI kosusunda JSON sonuc bulunamadi. stdout:\n{stdout}")

def run_mpi_once(launcher: str, process_count: int, a_path: Path, b_path: Path, timeout: int, verify: bool) -> dict[str, Any]:
    # Bu fonksiyon Python icinden sanki biz terminale yazi yaziyormusuz gibi
    # "mpiexec -n 4 python main.py" komutunu olusturur ve calistirir.
    command = [
        launcher,
        "-n", str(process_count),
        sys.executable,
        str(ROOT / "main.py"),
        "--a", str(a_path),
        "--b", str(b_path),
        "--benchmark",
        "--no-output", # Benchmark sirasinda diske yazma (I/O) darbogazi olmamasi icin output kapatilir
    ]
    if verify:
        command.append("--verify")

    # subprocess.run ile alt bir terminal (process) acilir ve komut islenir
    completed = subprocess.run(command, cwd=ROOT, env=thread_limited_env(), capture_output=True, text=True, timeout=timeout, check=False)

    if completed.returncode != 0:
        raise RuntimeError(f"MPI kosusu basarisiz oldu.\nKomut: {' '.join(command)}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}")

    return extract_json(completed.stdout)

def detect_windows_cpu() -> dict[str, Any]:
    # Hocanin raporda gormek istedigi donanim bilgilerini Windows PowerShell uzerinden otomatik ceker.
    script = (
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; "
        "[pscustomobject]@{"
        "cpu_model=$cpu.Name;"
        "physical_cores=$cpu.NumberOfCores;"
        "logical_processors=$cpu.NumberOfLogicalProcessors;"
        "} | ConvertTo-Json -Compress"
    )
    completed = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=False)
    return json.loads(completed.stdout.strip()) if completed.stdout.strip() else {}

def detect_hardware() -> dict[str, Any]:
    # Genel donanim ve isletim sistemi bilgilerini toparlar
    hardware: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }
    try:
        hardware.update(detect_windows_cpu())
    except Exception:
        pass
    return hardware

def create_pdf_report(path: Path, rows: list[dict[str, Any]], hardware: dict[str, Any]) -> None:
    # Toplanan tum metrikleri (Speedup, Efficiency vb.) alip Matplotlib ile gorsellestirir ve PDF yapar.
    import matplotlib
    matplotlib.use("Agg") # Ekrana pencere cikarmadan arkaplanda grafik uretmeyi saglar
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        # PDF sayfasi ve baslik ayarlari
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle("Python MPI Matris-Matris Carpimi Raporu", fontsize=16, y=0.97)

        # Donanim bilgileri bloğu
        info_lines = [
            f"CPU modeli: {hardware.get('cpu_model', 'Bilinmiyor')}",
            f"Fiziksel cekirdek: {hardware.get('physical_cores', 'Bilinmiyor')}",
            f"Mantiksal islemci: {hardware.get('logical_processors', 'Bilinmiyor')}",
            f"Isletim sistemi: {hardware.get('platform', 'Bilinmiyor')}",
            "Olcum: T_P toplam paralel sure; dosya okuma, dagitim, hesaplama ve toplama dahildir.",
        ]
        y_position = 0.92
        for line in info_lines:
            fig.text(0.08, y_position, line, fontsize=10)
            y_position -= 0.028

        # Veri Tablosu
        table_ax = fig.add_axes([0.06, 0.35, 0.88, 0.38])
        table_ax.axis("off")
        table_data = [
            [
                row["language"],
                row["matrix_size"],
                row["processes"],
                f"{row['parallel_time_seconds']:.6f}",
                f"{row['speedup']:.4f}",
                f"{row['efficiency']:.4f}",
            ]
            for row in rows
        ]
        table = table_ax.table(
            cellText=table_data,
            colLabels=["Dil", "N", "P", "T_P (sn)", "Speedup", "Efficiency"],
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.35)

        # Formul aciklamalari
        fig.text(
            0.08,
            0.25,
            "Formuller: S = T_1 / T_P, E = S / P. ",
            fontsize=10,
            wrap=True,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Speedup Grafiginin cizilmesi
        processes = [row["processes"] for row in rows]
        speedups = [row["speedup"] for row in rows]
        fig, ax = plt.subplots(figsize=(8.27, 5.5))
        
        # Gercek performans (Python MPI) ve Ideal performans (Dogrusal) cizgileri
        ax.plot(processes, speedups, marker="o", linewidth=2, label="Python MPI")
        ax.plot(processes, processes, linestyle="--", linewidth=1.5, label="Ideal speedup")
        ax.set_title("Process Sayisi - Speedup Grafigi")
        ax.set_xlabel("Process sayisi (P)")
        ax.set_ylabel("Speedup")
        ax.set_xticks(processes)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

def main() -> int:
    args = parse_args()
    processes = unique_processes(args.processes)
    
    # Matris dosyalari yoksa uyarir
    if not args.a.exists() or not args.b.exists():
        raise FileNotFoundError("a.txt ve b.txt bulunamadi; once generate_matrices.py kullanin")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    hardware = detect_hardware()
    
    # MPI komut cagiricisini (mpiexec) sistem PATH icerisinde bulur
    launcher = args.mpiexec or shutil.which("mpiexec")
    if not launcher:
         raise RuntimeError("mpiexec bulunamadi. MS-MPI kurulumunu kontrol edin.")

    print(f"CPU: {hardware.get('cpu_model', 'Bilinmiyor')}")
    print(f"Process senaryolari: {' '.join(str(p) for p in processes)}")

    rows: list[dict[str, Any]] = []

    # Her bir P (process) degeri icin donguyu baslatir (1, 2, 4, 8, 16)
    for process_count in processes:
        best_result: dict[str, Any] | None = None
        # Guvenilir olcum icin testleri birden fazla kez tekrarlayip en iyi (en kisa) sureyi seciyor
        for repeat_index in range(1, args.repeat + 1):
            print(f"P={process_count}, tekrar={repeat_index}/{args.repeat} calisiyor...")
            result = run_mpi_once(launcher, process_count, args.a, args.b, args.timeout, args.verify)
            if best_result is None or result["parallel_time_seconds"] < best_result["parallel_time_seconds"]:
                best_result = result

        assert best_result is not None
        rows.append(best_result)

    # --- PERFORMANS METRIKLERI HESAPLAMASI ---
    # T_1 (Baseline) suresi: P=1 iken gecen sure
    baseline_time = next(row for row in rows if row["processes"] == 1)["parallel_time_seconds"]
    
    for row in rows:
        # Speedup (Hizlanma) = T_1 / T_P
        row["speedup"] = baseline_time / row["parallel_time_seconds"]
        # Efficiency (Verimlilik) = Speedup / Process Sayisi
        row["efficiency"] = row["speedup"] / row["processes"]

    # Sonuclari gorsellestirmek icin rapor uretici fonksiyonu cagirir
    pdf_path = args.results_dir / "python_report.pdf"
    create_pdf_report(pdf_path, rows, hardware)

    # Sonuclari ayni zamanda terminale de tablo olarak basar
    print("\nSonuclar:")
    for row in rows:
        print(f"P={row['processes']:>2}  T_P={row['parallel_time_seconds']:.6f}s  S={row['speedup']:.4f}  E={row['efficiency']:.4f}")
    
    print(f"\nRapor hazirlandi: {pdf_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())