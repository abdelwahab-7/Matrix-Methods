#include <iostream>
#include <cppad/cppad.hpp>
#include <linalg.hpp>
#include <chrono>
#include <random>

using namespace std;

using ADScalar = CppAD::AD<double>;
const int n = 10000;

int main() {
  Vector<ADScalar> x(n);
  CppAD::vector<ADScalar> ax(n);

  for (int i = 0; i < n; i++) {
    x[i] = 1.0;
    ax[i] = x[i];
  }
  CppAD::Independent(ax);
  for (int i = 0; i < n; i++)
    x[i] = ax[i];

  Matrix<ADScalar> A(n, n);

  mt19937 rng(42);
  uniform_real_distribution<double> dist(-1.0, 1.0);

  vector<double> row_sum(n, 0.0);

  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      double val = dist(rng);

      A[i][j] = val;
      A[j][i] = val;

      row_sum[i] += abs(val);
      row_sum[j] += abs(val);
    }
  }
  double m = 2.0;
  double L = 0.0;
  for (int i = 0; i < n; i++) {
    A[i][i] = row_sum[i] + i + 1;
    L = max(L, 2.0 * (2.0 * row_sum[i] + i + 1));
  }
  const double STEP_SIZE = 4.0 / pow(sqrt(L) + sqrt(m), 2);

  const double BETA = pow((sqrt(L) - sqrt(m)) / (sqrt(L) + sqrt(m)), 2);


  ADScalar result = x * (A * x);
  
  CppAD::vector<ADScalar> ay(1);
  ay[0] = result;

  CppAD::ADFun<double> f(ax, ay);
  CppAD::vector<double> point(n);
  for (int i = 0; i < n; i++)
    point[i] = 1.0;

  auto start = chrono::high_resolution_clock::now();
  int it = 1;
  vector<double> z_k(n, 0.0);
  while (true) {
    cout << "epoch: " << it++ << '\n';
    double value = f.Forward(0, point)[0];

    CppAD::vector<double> grad = f.Jacobian(point);
    cout << "f(x) = " << value << ", at: x = " << "[" << point[0] << ", " << point[1] << ']' << '\n';
    cout << "gradient = [" << grad[0] << ", " << grad[1] << "]\n";

    double grad_norm = 0.0;
    for (int i = 0; i < n; i++){
      grad_norm += grad[i] * grad[i];
    }

    grad_norm = sqrt(grad_norm);

    if (grad_norm < 1e-5){
        break;
    }

    for (int i = 0; i < n; i++) {
      z_k[i] = BETA * z_k[i] - STEP_SIZE * grad[i];
      point[i] += z_k[i];
    }
  }
  auto end = chrono::high_resolution_clock::now();
  chrono::duration<double> elapsed = end - start;

  cout << "\nTime taken: " << elapsed.count() << " seconds\n";
  return 0;
}

