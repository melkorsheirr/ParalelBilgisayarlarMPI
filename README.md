# MPI İle Paralel Matris Çarpımı: C ve Python Performans Analizi
Bu proje, Yüksek Başarımlı Hesaplama (HPC) prensipleri doğrultusunda, Message Passing Interface (MPI) kullanılarak dağıtık bellek mimarisinde paralel matris çarpımı (C = A x B) algoritmasının gerçeklenmesini ve performans analizini içermektedir.
Proje, alt seviye bir dil olan C (MS-MPI) ve yüksek seviyeli bir dil olan Python (mpi4py) kullanılarak iki ayrı versiyonda geliştirilmiş; dillerin ve donanım mimarisinin paralel işlem senaryolarındaki çalışma zamanı performansları kıyaslanmıştır.

🚀 Özellikler

  Master-Worker Paradigması: Veriler kök (master) düğümden işçi (worker) düğümlere MPI_Scatterv ile dağıtılır ve sonuçlar MPI_Gatherv ile toplanır.

  Çoklu Dil Desteği: Aynı algoritmanın saf C döngüleri ve optimize edilmiş Python (NumPy) versiyonları mevcuttur.

  Otomatik Karşılaştırma (Benchmark): Geliştirilen test betiği sayesinde farklı işlemci sayısı ($P$) senaryoları otomatik test edilir ve Hızlanma (Speedup) grafikleri PDF olarak üretilir.

  Seri Doğrulama: Paralel çarpım sonuçları, hatalara karşı tek çekirdekli seri çarpım ile algoritmik olarak doğrulanır.

🛠️ Gereksinimler

  Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki araçların kurulu olması gerekmektedir:

  C Ortamı: GCC veya MSVC Derleyici, MS-MPI (Windows) veya OpenMPI/MPICH (Linux/macOS)

  Python Ortamı: Python 3.8+, mpi4py, numpy, matplotlib

📂 Proje Yapısı

  main.c : C dili ile yazılmış MPI paralel matris çarpım kodu.

  main.py : Python ve mpi4py kullanılarak yazılmış paralel matris çarpım kodu.

  benchmark.py : C ve Python kodunu otomatik derleyen, test senaryolarını çalıştıran ve rapor grafiklerini üreten otomasyon betiği.

  a.txt / b.txt : Örnek girdi matris dosyaları.

*** Not: Bu proje, üniversitelerin "Paralel Bilgisayarlar" veya "Yüksek Başarımlı Hesaplama" dersleri için örnek teşkil etmesi amacıyla hazırlanmıştır.
