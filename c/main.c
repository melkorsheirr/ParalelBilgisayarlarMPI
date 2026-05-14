#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

// Matris boyutunu ve verilerini tek bir yapida (struct) tutuyoruz.
// Verileri 2D array (pointer to pointer) yerine 1D array olarak tutuyoruz, 
// cunku MPI fonksiyonlari (Scatter, Gather vb.) bellekte ardisik (contiguous) veri bekler.
typedef struct {
    int n;
    double *data;
} Matrix;

// Dosyadan matrisi okuma fonksiyonu (Sadece Rank 0 tarafindan cagirilir)
Matrix read_matrix(const char *filename) {
    Matrix m = {0, NULL};
    FILE *f = fopen(filename, "r");
    if (!f) return m; // Dosya acilamazsa bos matris don

    // Ilk satir matrisin N boyutunu verir
    if (fscanf(f, "%d", &m.n) != 1 || m.n <= 0) {
        fclose(f);
        return m;
    }

    // N x N boyutunda bellek tahsis ediliyor
    m.data = (double *)malloc(m.n * m.n * sizeof(double));
    if (!m.data) {
        fclose(f);
        m.n = 0;
        return m;
    }

    // Matris elemanlari okunup 1D diziye yerlestiriliyor
    for (int i = 0; i < m.n * m.n; i++) {
        if (fscanf(f, "%lf", &m.data[i]) != 1) {
            free(m.data);
            m.data = NULL;
            m.n = 0;
            break;
        }
    }
    fclose(f);
    return m;
}

// Hesaplanan sonuc matrisini dosyaya yazdirma fonksiyonu
void write_matrix(const char *filename, const Matrix *m) {
    FILE *f = fopen(filename, "w");
    if (!f) return;

    // Once matris boyutu, sonra veriler yazdiriliyor. (Pointer oldugu icin -> kullanilir)
    fprintf(f, "%d\n", m->n);
    for (int i = 0; i < m->n; i++) {
        for (int j = 0; j < m->n; j++) {
            fprintf(f, "%.10g ", m->data[i * m->n + j]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
}

// Her process'in kendi payina dusen C matrisi parcasini hesapladigi fonksiyon
// C = A(local) x B(tamami)
void compute_local_c(const double *local_a, const double *b, double *local_c, int local_rows, int n) {
    for (int i = 0; i < local_rows * n; i++) {
        local_c[i] = 0.0;
    }

    for (int i = 0; i < local_rows; i++) {
        for (int k = 0; k < n; k++) {
            double a_ik = local_a[i * n + k]; 
            
            for (int j = 0; j < n; j++) {
                local_c[i * n + j] += a_ik * b[k * n + j];
            }
        }
    }
}

int main(int argc, char **argv) {
    // MPI Ortamini baslat
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Su anki process'in kimligi (0, 1, 2...)
    MPI_Comm_size(MPI_COMM_WORLD, &size); // Toplam process sayisi

    // Varsayilan dosya isimleri ve secenekler
    const char *file_a = "a.txt";
    const char *file_b = "b.txt";
    const char *file_c = "c.txt";
    int no_output = 0;
    int verify = 0;
    int benchmark = 0;

    // Komut satiri argumanlarini ayristirma (Parse)
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--a") == 0 && i + 1 < argc) file_a = argv[++i];
        else if (strcmp(argv[i], "--b") == 0 && i + 1 < argc) file_b = argv[++i];
        else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) file_c = argv[++i];
        else if (strcmp(argv[i], "--no-output") == 0) no_output = 1;
        else if (strcmp(argv[i], "--verify") == 0) verify = 1;
        else if (strcmp(argv[i], "--benchmark") == 0) benchmark = 1;
    }

    Matrix matrix_a = {0, NULL};
    Matrix matrix_b = {0, NULL};
    Matrix matrix_c = {0, NULL};
    int matrix_n = 0;
    int read_error = 0;

    // Sureleri tutacagimiz degiskenler
    double total_start = 0.0, compute_start = 0.0;
    double total_elapsed = 0.0, compute_elapsed = 0.0;

    // Tum process'leri ayni noktada bulusturup sayaci baslatiyoruz
    MPI_Barrier(MPI_COMM_WORLD);
    total_start = MPI_Wtime();

    // Sadece Rank 0 (Master) matrisleri dosyadan okur
    if (rank == 0) {
        matrix_a = read_matrix(file_a);
        matrix_b = read_matrix(file_b);

        // Hata kontrolleri
        if (!matrix_a.data || !matrix_b.data) {
            read_error = 1;
        } else if (matrix_a.n != matrix_b.n) {
            read_error = 1;
        } else {
            matrix_n = matrix_a.n;
        }
    }

    // Dosya okunurken hata olduysa diger process'lere haber ver ve programi sonlandir
    MPI_Bcast(&read_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (read_error) {
        if (rank == 0) fprintf(stderr, "HATA: Dosyalar okunamadi veya boyutlar uyumsuz.\n");
        MPI_Finalize();
        return 1;
    }

    // Matrisin N boyutunu Master process (0), tum isci (worker) process'lere yayinliyor
    MPI_Bcast(&matrix_n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Dagitim stratejisi dizileri: Her process kac satir (sendcounts) alacak ve 
    // okumaya kacinci index'ten (displs) baslanacak
    int *sendcounts = (int *)malloc(size * sizeof(int));
    int *displs = (int *)malloc(size * sizeof(int));
    int *rows_per_rank = (int *)malloc(size * sizeof(int));

    // N tam bolunmeyebilir. Temel satir sayisi (base_rows) ve artan satirlar (extra_rows)
    int base_rows = matrix_n / size;
    int extra_rows = matrix_n % size;

    int current_displ = 0;
    for (int i = 0; i < size; i++) {
        // Artan satirlari ilk 'extra_rows' process'ine 1'er 1'er yediriyoruz
        int r = base_rows + (i < extra_rows ? 1 : 0);
        rows_per_rank[i] = r;
        sendcounts[i] = r * matrix_n; // Bir satirda N eleman var
        displs[i] = current_displ;
        current_displ += sendcounts[i];
    }

    // Bu process'in alacagi satir sayisi
    int local_row_count = rows_per_rank[rank];

    // Master (0) haric digerleri, B matrisi icin bellek tahsis ediyor
    if (rank != 0) {
        matrix_b.n = matrix_n;
        matrix_b.data = (double *)malloc(matrix_n * matrix_n * sizeof(double));
    }

    // B matrisinin TAMAMI butun process'lere Bcast ile gonderiliyor
    // (Cunku her satir, B'nin butun sutunlariyla carpilmak zorunda)
    MPI_Bcast(matrix_b.data, matrix_n * matrix_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Her process, A matrisinden kendi payina dusen satirlari tutacak belleki ayiriyor
    double *local_a = (double *)malloc(local_row_count * matrix_n * sizeof(double));

    // Scatterv (Scatter Variable): A matrisinin satirlarini esit olmayan parcalar 
    // halinde (artik satirlardan dolayi) process'lere dagitir
    MPI_Scatterv(rank == 0 ? matrix_a.data : NULL, sendcounts, displs, MPI_DOUBLE,
                 local_a, local_row_count * matrix_n, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    // Iletisim (dagitim) bitti, saf matematiksel hesaplama (compute) basliyor
    MPI_Barrier(MPI_COMM_WORLD);
    compute_start = MPI_Wtime();

    // Local C matrisi (Sonucun sadece bu process'e ait kismi) hesaplanir
    double *local_c = (double *)malloc(local_row_count * matrix_n * sizeof(double));
    compute_local_c(local_a, matrix_b.data, local_c, local_row_count, matrix_n);

    compute_elapsed = MPI_Wtime() - compute_start; // Saf hesaplama suresi

    // Sadece Rank 0 (Master), sonuclari toplamak icin devasa C matrisine bellek ayirir
    if (rank == 0) {
        matrix_c.n = matrix_n;
        matrix_c.data = (double *)malloc(matrix_n * matrix_n * sizeof(double));
    }

    // Gatherv (Gather Variable): Her process'in urettigi local_c parcalari 
    // Master (0) process'inde sirasiyla (displs ve sendcounts referans alinarak) toplanir
    MPI_Gatherv(local_c, local_row_count * matrix_n, MPI_DOUBLE,
                rank == 0 ? matrix_c.data : NULL, sendcounts, displs, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    total_elapsed = MPI_Wtime() - total_start; // Kodun bastan sona tum (Total) calisma suresi

    // Performans analizi icin tum process'lerin gecirdigi max sureyi (darbogazi) baz aliyoruz
    double max_total_elapsed, max_compute_elapsed;
    MPI_Reduce(&total_elapsed, &max_total_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&compute_elapsed, &max_compute_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Isci (Worker) process'ler isini bitirdi, bellekleri temizleyip cikis yapiyorlar
    if (rank != 0) {
        free(matrix_b.data);
        free(local_a);
        free(local_c);
        free(sendcounts);
        free(displs);
        free(rows_per_rank);
        MPI_Finalize();
        return 0;
    }

    // -- BURADAN ASAGISI SADECE RANK 0 (MASTER) ICIN --

    int verified = -1; 
    if (verify) {
        // Seri dogrulama: Sonuclarin dogru oldugundan emin olmak icin Rank 0 tek basina hesaplama yapar
        double *serial_c = (double *)malloc(matrix_n * matrix_n * sizeof(double));
        compute_local_c(matrix_a.data, matrix_b.data, serial_c, matrix_n, matrix_n);
        verified = 1;
        // Paralel uretilen C matrisi ile seri uretilen C matrisi kiyaslanir
        for (int i = 0; i < matrix_n * matrix_n; i++) {
            if (fabs(matrix_c.data[i] - serial_c[i]) > 1e-8) {
                verified = 0; // Hata bulundu
                break;
            }
        }
        free(serial_c);
        if (!verified) {
            fprintf(stderr, "HATA: Dogrulama basarisiz! Paralel sonuc seri sonuc ile ayni degil.\n");
        }
    }

    // Sonuclari txt dosyasina yazdir (Benchmark sirasinda I/O yuku olmamasi icin kapatilabilir)
    if (!no_output) {
        write_matrix(file_c, &matrix_c);
    }

    // Ciktilar: Python tarafindan okunacaksa (benchmark=1) JSON basilir, yoksa kullanici dostu tablo basilir
    if (benchmark) {
        printf("{");
        printf("\"language\": \"C\", ");
        printf("\"matrix_size\": %d, ", matrix_n);
        printf("\"processes\": %d, ", size);
        printf("\"parallel_time_seconds\": %.9f, ", max_total_elapsed);
        printf("\"compute_time_seconds\": %.9f, ", max_compute_elapsed);
        printf("\"output_written\": %s, ", no_output ? "false" : "true");
        printf("\"verified\": %s", verified == 1 ? "true" : (verified == 0 ? "false" : "null"));
        printf("}\n");
    } else {
        printf("\n==================================================\n");
        printf(">>> MPI PARALEL MATRIS CARPIMI SONUCLARI (C) <<<\n");
        printf("==================================================\n");
        printf("[-] Matris Boyutu (N)        : %d x %d\n", matrix_n, matrix_n);
        printf("[-] Kullanilan Process (P)   : %d\n", size);
        printf("[-] Toplam Paralel Sure (T_p): %.6f saniye\n", max_total_elapsed);
        printf("    |-- (Iletisim + Hesaplama suresinin tamami)\n");
        printf("[-] Sadece Hesaplama Suresi  : %.6f saniye\n", max_compute_elapsed);
        printf("    |-- (Iletisim maliyetleri haric saf matematik)\n");
        
        if (verify) {
            printf("[-] Dogrulama Testi          : %s\n", verified ? "[BASARILI] Sonuclar tamamen eslesti" : "[BASARISIZ] Hatali hesaplama!");
        }
        
        if (!no_output) {
            printf("[-] Sonuc Dosyasi            : %s\n", file_c);
        }
        printf("==================================================\n\n");
    }

    // Heap (dinamik bellek) temizligi
    free(matrix_a.data);
    free(matrix_b.data);
    free(matrix_c.data);
    free(local_a);
    free(local_c);
    free(sendcounts);
    free(displs);
    free(rows_per_rank);

    // MPI'i guvenli sekilde kapat
    MPI_Finalize();
    return 0;
}