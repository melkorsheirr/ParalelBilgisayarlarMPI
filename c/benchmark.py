from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

# Test edilecek varsayilan process (cekirdek) sayilari
DEFAULT_PROCESSES = [1, 2, 4, 8, 16]
# Bu Python dosyasinin bulundugu dizin (c klasoru)
ROOT = Path(__file__).resolve().parent
# Projenin ana dizini (mpi_matrix_homework klasoru)
PROJECT_ROOT = ROOT.parent
# Derleme sonucunda olusacak C calistirilabilir dosyasinin adi
EXECUTABLE_NAME = "main.exe"

def parse_args() -> argparse.Namespace:
    # Terminalden girilen ayarlari (flag'leri) okumak icin argparse kullaniyoruz
    parser = argparse.ArgumentParser(description="C MPI matris carpimi otomatik benchmark (Sadelestirilmis)")
    parser.add_argument("--a", type=Path, default=PROJECT_ROOT / "a.txt", help="A matrisi dosyasi")
    parser.add_argument("--b", type=Path, default=PROJECT_ROOT / "b.txt", help="B matrisi dosyasi")
    parser.add_argument("--processes", type=int, nargs="+", default=DEFAULT_PROCESSES, help="Process sayilari")
    parser.add_argument("--repeat", type=int, default=1, help="Tekrar sayisi (Ortalama almak icin)")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="PDF ciktisi klasoru")
    parser.add_argument("--mpiexec", type=str, default=os.environ.get("MPIEXEC"), help="Ozel MPI calistirici yolu")
    parser.add_argument("--timeout", type=int, default=3600, help="Zaman asimi (Sonsuz donguyu onlemek icin)")
    parser.add_argument("--verify", action="store_true", help="Dogrulama yapar (Seri carpim ile kiyaslar)")
    parser.add_argument("--skip-build", action="store_true", help="Derleme adimini atlar (Zaten derlendiyse hizlandirir)")
    return parser.parse_args()

def unique_processes(processes: list[int]) -> list[int]:
    # Kullanici ayni process sayisini iki kez girerse (orn: 4 4 8) bunu teke dusurur
    # Ayrica formuller (Speedup) icin P=1 senaryosu sart oldugundan, listede yoksa zorla ekler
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

def find_compiler() -> str:
    # Sistemde kurulu olan C derleyicisini otomatik bulur.
    # Oncelik Microsoft Visual Studio (cl), sonra MinGW (gcc).
    cl = shutil.which("cl")
    if cl: return "cl"
    gcc = shutil.which("gcc")
    if gcc: return "gcc"
    raise RuntimeError("C derleyicisi (gcc veya cl.exe) bulunamadi.")

def build_executable() -> Path:
    # C kodunu makine diline cevirip .exe olusturan fonksiyon
    source = ROOT / "main.c"
    output = ROOT / EXECUTABLE_NAME
    compiler = find_compiler()
    print(f"[*] Derleyici algilandi: {compiler}")

    # Microsoft MPI kutuphane dosyalarinin varsayilan konumlari
    msmpi_inc = os.environ.get("MSMPI_INC", r"C:\Program Files (x86)\Microsoft SDKs\MPI\Include")
    msmpi_lib = os.environ.get("MSMPI_LIB64", r"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64")

    if not os.path.isdir(msmpi_inc):
        raise RuntimeError("MS-MPI SDK Include dizini bulunamadi. msmpisdk.msi kurun.")

    # Derleyiciye gore terminal komutunu hazirla (Kutuphane yollarini dahil ederek)
    if "cl" in compiler.lower():
        cmd = [
            compiler, str(source), f"/I{msmpi_inc}", f"/I{msmpi_inc}\\x64",
            "/O2", "/Fe:" + str(output), f"/link", f"/LIBPATH:{msmpi_lib}", "msmpi.lib",
        ]
    else:
        cmd = [
            compiler, str(source), "-o", str(output),
            f"-I{msmpi_inc}", f"-I{os.path.join(msmpi_inc, 'x64')}",
            f"-L{msmpi_lib}", "-lmsmpi", "-lm", "-O2",
        ]

    # subprocess ile komutu terminalde sanki biz yaziyormusuz gibi calistir
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"Derleme basarisiz.\n{result.stderr}")
    
    print(f"[*] Derleme basarili: {output.name}")
    return output

def extract_json(stdout: str) -> dict[str, Any]:
    # C programinin terminale bastigi ciktilar arasindan {...} seklindeki JSON verisini ayiklar
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise RuntimeError(f"MPI JSON sonuc bulunamadi. stdout:\n{stdout}")

def run_mpi_once(launcher: str, executable: Path, process_count: int, a_path: Path, b_path: Path, timeout: int, verify: bool) -> dict[str, Any]:
    # Derlenmis C programini mpiexec ile calistiran ana fonksiyon
    command = [
        launcher, "-n", str(process_count), str(executable),
        "--a", str(a_path), "--b", str(b_path), "--benchmark", "--no-output"
    ]
    if verify: command.append("--verify")

    # Terminalde calistir ve ciktilari yakala
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if completed.returncode != 0:
        raise RuntimeError(f"Kosusu basarisiz.\n{completed.stderr}")
    return extract_json(completed.stdout)

def detect_windows_cpu() -> dict[str, Any]:
    # Hocanin raporda gormek istedigi donanim bilgilerini PowerShell uzerinden otomatik ceker
    script = (
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; "
        "[pscustomobject]@{cpu_model=$cpu.Name; physical_cores=$cpu.NumberOfCores; logical_processors=$cpu.NumberOfLogicalProcessors} | ConvertTo-Json -Compress"
    )
    completed = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=False)
    return json.loads(completed.stdout.strip()) if completed.stdout.strip() else {}

def create_pdf_report(path: Path, rows: list[dict[str, Any]], hardware: dict[str, Any]) -> None:
    # Elde edilen sonuclari (Speedup, T_P) PDF formatinda raporlastirir
    import matplotlib
    matplotlib.use("Agg") # Ekrana pencere acmadan arkaplanda grafik cizmek icin
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        # Sayfa yapisi ve baslik
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle("C MPI Matris-Matris Carpimi Raporu", fontsize=16, y=0.97)

        # Donanim bilgileri yazisi
        info_lines = [
            f"CPU modeli: {hardware.get('cpu_model', 'Bilinmiyor')}",
            f"Fiziksel cekirdek: {hardware.get('physical_cores', 'Bilinmiyor')}",
            f"Mantiksal islemci: {hardware.get('logical_processors', 'Bilinmiyor')}",
            "Olcum: T_P toplam paralel sure; dosya okuma, dagitim, hesaplama ve toplama dahildir.",
        ]
        y_position = 0.92
        for line in info_lines:
            fig.text(0.08, y_position, line, fontsize=10)
            y_position -= 0.028

        # Sonuclari tablo seklinde rapora ekle
        table_ax = fig.add_axes([0.06, 0.35, 0.88, 0.38])
        table_ax.axis("off")
        table_data = [[row["language"], row["matrix_size"], row["processes"], f"{row['parallel_time_seconds']:.6f}", f"{row['speedup']:.4f}", f"{row['efficiency']:.4f}"] for row in rows]
        table = table_ax.table(cellText=table_data, colLabels=["Dil", "N", "P", "T_P (sn)", "Speedup", "Efficiency"], loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.35)

        fig.text(0.08, 0.25, "Formuller: S = T_1 / T_P, E = S / P.", fontsize=10)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Speedup (Hizlanma) Grafigi cizimi
        processes = [row["processes"] for row in rows]
        speedups = [row["speedup"] for row in rows]
        fig, ax = plt.subplots(figsize=(8.27, 5.5))
        
        # Gercek performans (C MPI) ve Ideal performans cizgileri
        ax.plot(processes, speedups, marker="o", linewidth=2, label="C MPI")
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
    
    # Veri dosyalari eksikse calismayi durdur
    if not args.a.exists() or not args.b.exists():
        raise FileNotFoundError("a.txt ve b.txt bulunamadi.")

    # Sonuclarin kaydedilecegi klasoru olustur
    args.results_dir.mkdir(parents=True, exist_ok=True)
    
    # Eger onceden derlendiyse ve --skip-build flagi verildiyse derlemeyi atla, degilse derle
    executable = build_executable() if not args.skip_build else ROOT / EXECUTABLE_NAME
    if not executable.exists():
        raise FileNotFoundError(f"{executable} bulunamadi. Oncelikle derleyin.")

    hardware = detect_windows_cpu()
    launcher = args.mpiexec or shutil.which("mpiexec")
    
    print(f"CPU: {hardware.get('cpu_model', 'Bilinmiyor')}")
    print(f"Process senaryolari: {' '.join(str(p) for p in processes)}")

    rows: list[dict[str, Any]] = []

    # Her bir process senaryosu (1, 2, 4, 8, 16) icin testleri calistir
    for process_count in processes:
        best_result: dict[str, Any] | None = None
        # Sonuclarin daha saglikli olmasi icin ayni testi birden fazla kez calistirip en iyi sureyi alabiliriz
        for repeat_index in range(1, args.repeat + 1):
            print(f"P={process_count}, tekrar={repeat_index}/{args.repeat} calisiyor...")
            result = run_mpi_once(launcher, executable, process_count, args.a, args.b, args.timeout, args.verify)
            
            # En iyi (en kisa) sureli kosuyu kaydet
            if best_result is None or result["parallel_time_seconds"] < best_result["parallel_time_seconds"]:
                best_result = result
        assert best_result is not None
        rows.append(best_result)

    # Speedup (S = T1 / Tp) ve Efficiency (E = S / P) hesaplamalari
    baseline_time = next(row for row in rows if row["processes"] == 1)["parallel_time_seconds"]
    for row in rows:
        row["speedup"] = baseline_time / row["parallel_time_seconds"]
        row["efficiency"] = row["speedup"] / row["processes"]

    # Elde edilen tum verileri kullanarak PDF raporunu olustur
    pdf_path = args.results_dir / "c_report.pdf"
    create_pdf_report(pdf_path, rows, hardware)

    # Ekrana kisa bir ozet bas
    print("\nSonuclar:")
    for row in rows:
        print(f"P={row['processes']:>2}  T_P={row['parallel_time_seconds']:.6f}s  S={row['speedup']:.4f}  E={row['efficiency']:.4f}")
    
    print(f"\nRapor hazirlandi: {pdf_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())