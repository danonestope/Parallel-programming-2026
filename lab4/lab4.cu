#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <random>
#include <cuda_runtime.h>

using namespace std;

const string matrix1_path = "matrix1.txt";
const string matrix2_path = "matrix2.txt";
const string result_path  = "endfile.txt";

#define CUDA_CHECK(call)                                             \
    do {                                                             \
        cudaError_t error = call;                                    \
        if (error != cudaSuccess) {                                  \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " \
                      << cudaGetErrorString(error) << std::endl;     \
            exit(EXIT_FAILURE);                                      \
        }                                                            \
    } while (0)

// ---------- Генерация матрицы ----------
void create_matrix(const string& filename, const int& size) {
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<> dist(-5, 5);

    ofstream file(filename);
    if (!file.is_open()) {
        cerr << "Ошибка создания файла" << endl;
        return;
    }
    file << size << endl;
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            file << dist(gen) << " ";
        }
        file << endl;
    }
    file.close();
}

// ---------- Чтение матрицы в плоский массив ----------
vector<int> read_matrix_flat(const string& name, int& n) {
    ifstream file(name);
    if (!file.is_open()) {
        cerr << "Ошибка: Не удалось открыть файл " << name << endl;
        return {};
    }
    file >> n;
    vector<int> m((size_t)n * n);
    for (size_t i = 0; i < m.size(); ++i) file >> m[i];
    file.close();
    return m;
}

// ---------- ЯДРО CUDA ----------
__global__ void matrixMulKernel(const int* A, const int* B, int* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        int sum = 0;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ---------- Запись результата ----------
void write_in_file(const vector<int>& matrix, int n,
                   const long long mks, const long long sec, const long long ms,
                   const string& result_path) {
    ofstream file(result_path);
    if (!file.is_open()) { cerr << "Ошибка создания файла" << endl; return; }
    file << n << endl;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) file << matrix[(size_t)i * n + j] << " ";
        file << endl;
    }
    file.close();

    cout << endl << "Время умножения матриц (GPU, только ядро): " << endl;
    cout << sec << " секунд" << endl;
    cout << ms  << " милисекунд" << endl;
    cout << mks << " микросекунд" << endl;
    cout << "Объем задачи (n^3): " << (long long)n * n * n << " операций" << endl;
    cout << "Матрица записана в файл: endfile" << endl << endl;
}

// ---------- CPU-версия для проверки ----------
vector<int> multiplication_cpu(const vector<int>& A,
                               const vector<int>& B, int n) {
    vector<int> C((size_t)n * n, 0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            int s = 0;
            for (int k = 0; k < n; ++k) s += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            C[(size_t)i * n + j] = s;
        }
    return C;
}

int main(int argc, char** argv) {
    int block_size = 16;
    int do_check   = 1;
    if (argc > 1) block_size = atoi(argv[1]);
    if (argc > 2) do_check   = atoi(argv[2]);

    cout << "Выбор: \n 1. Создать свою рандомную матрицу(вместе с файлом) \n 2. Взять готовые файлы с матрицами" << endl;
    cout << "Ваш выбор: ";
    int choose = 0;
    cin >> choose;

    int N = 0;
    if (choose == 1) {
        int size;
        cout << "Выберите количество строк и столбцов: ";
        cin >> size;
        create_matrix(matrix1_path, size);
        create_matrix(matrix2_path, size);
        N = size;
    } else if (choose == 2) {
        // размер узнаем при чтении
    } else {
        cout << "Такого числа нет. Конец программы!";
        return 0;
    }

    int n1 = 0, n2 = 0;
    auto h_A = read_matrix_flat(matrix1_path, n1);
    auto h_B = read_matrix_flat(matrix2_path, n2);

    if (h_A.empty() || h_B.empty()) return 1;
    if (n1 != n2) {
        cerr << "Ошибка: Размеры матриц не совпадают: " << n1 << " vs " << n2 << endl;
        return 1;
    }
    N = n1;
    size_t bytes = (size_t)N * N * sizeof(int);

    int *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(block_size, block_size);
    dim3 blocksPerGrid((N + block_size - 1) / block_size,
                       (N + block_size - 1) / block_size);

    cout << "lab4 | Конфигурация: блок " << block_size << "x" << block_size
         << " (" << block_size * block_size << " потоков), "
         << "сетка " << blocksPerGrid.x << "x" << blocksPerGrid.y
         << ", N = " << N << endl;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    matrixMulKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_kernel = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_kernel, start, stop));

    vector<int> h_C((size_t)N * N);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    if (do_check) {
        auto h_C_cpu = multiplication_cpu(h_A, h_B, N);
        int max_diff = 0;
        for (size_t i = 0; i < h_C.size(); ++i)
            max_diff = max(max_diff, abs(h_C[i] - h_C_cpu[i]));
        cout << "Максимальное расхождение с CPU: " << max_diff
             << (max_diff == 0 ? "  [OK]" : "  [ОШИБКА]") << endl;
    }

    long long total_microseconds = (long long)(ms_kernel * 1000.0f);
    long long sec = total_microseconds / 1'000'000;
    long long ms  = (total_microseconds % 1'000'000) / 1'000;
    long long mks = total_microseconds % 1'000;

    write_in_file(h_C, N, mks, sec, ms, result_path);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    cout << "Проверка через NumPy:" << endl;
    system("python check.py");

    return 0;
}