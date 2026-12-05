#include <bits/stdc++.h>
#include <cassert>
#include <random>
#include <vector>
using namespace std;

struct Vector {
  int n;
  vector<float> v;
  Vector(int n) : n(n), v(n){}

  float& operator[](int i) {
    return v[i];
  }

  const float& operator[](int i) const{
    return v[i];
  }
};


struct Matrix {
  int m;
  int n;
  float total_norms;
  float frobenuis;

  vector<vector<float>> M;
  vector<float> norms;
  Matrix(int m, int n) : n(n), m(m), total_norms(0.0f), frobenuis(0.0f),M(m, vector<float> (n, 0.0f)), norms(m, 0.0f) {}

  vector<float>& operator[](int i) {
    return M[i];
  }
  const vector<float>& operator[](int i) const{
    return M[i];
  }
  /*
  Matrix& operator=(const Matrix& other) {
    if (this == &other) {
      return *this;
    }
    m = other.m;
    n = other.n;
    M = other.M;
    return *this;
  }
  */

  void print() const {
    cout << '[';
    for (int i = 0; i < m; ++i) {
      if (i > 0) {
        cout << ",\n ";
      }
      cout << '[';
      for (int j = 0; j < n; ++j) {
        cout << M[i][j];
        if (j + 1 < n) {
          cout << ", ";
        }
      }
      cout << ']';
    }
    cout << "]\n";
  }

  Matrix T() const {
    Matrix t(n, m);
    for (int i = 0; i < m; i++) {
      for (int j = 0; j < n; j++) {
        t[j][i] = M[i][j];
      }
    }
    return t;
  }

  const float Sl2_norm(int j) const {
    float sz = 0.0f;
    for (int i = 0; i < (int) n; i++) {
      sz += (M[j][i] * M[j][i]);
    }
    return sz;
  }

  const float SFrobenius() {
    float frobenuis = 0.0f;
    for (int i = 0; i < m; i++) {
      for (int j = 0; j < n; j++) {
        frobenuis += M[i][j] * M[i][j];
      }
    }
    return frobenuis;
  }

  void compute_norms() {
    for (int i = 0; i < m; i++) {
      norms[i] = Sl2_norm(i);
      total_norms += norms[i];
    }
  }
};

float Error(float A_frob, float B_frob) {
  float error = A_frob - B_frob;
  return error * error;
}

float norms_sum(const vector<float> &Anorms, const vector<float>& Bnorms, int idx) {
  float S = 0.0f;
  for (int i = 0; i < idx; i++) {
    S += Anorms[i] * Bnorms[i];
  }
  return S;
}

vector<float> Prob(const vector<float> &Anorms, const vector<float>& Bnorms, int idx) {
  float S = norms_sum(Anorms, Bnorms, idx);
  assert(S > 0.0f);
  vector<float> P(idx, 0.0f);
  for (int i = 0; i < idx; i++) {
    P[i] = (Anorms[i] * Bnorms[i]) / S;
  }
  return P;
}

float frobenius_diff_sq(const Matrix& X, const Matrix& Y) {
  assert(X.m == Y.m && X.n == Y.n);
  float total = 0.0f;
  for (int i = 0; i < X.m; ++i) {
    for (int j = 0; j < X.n; ++j) {
      float diff = X[i][j] - Y[i][j];
      total += diff * diff;
    }
  }
  return total;
}

Matrix outer_product(const vector<float>& c, const vector<float>& r) {
  assert(!c.empty() && !r.empty());
  int m = c.size();
  int n = r.size();

  Matrix R_1(m, n);
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      R_1[i][j] = c[i] * r[j];
    }
  }
  return R_1;
}

Matrix operator*(const Matrix& A, const Matrix& B) {
  assert(A.n == B.m);
  Matrix AB(A.m, B.n);
  for (int i = 0; i < A.m; i++) {
    for (int k = 0; k < A.n; k++) {
      float a = A[i][k];
      for (int j = 0; j < B.n; j++) {
        AB[i][j] += a * B[k][j];
      }
    }
  }
  return AB;
}

Matrix operator+(const Matrix& C, const Matrix& R) {
  assert(C.m == R.m && C.n == R.n);
  Matrix CR(C.m, C.n);
  for (int i = 0; i < C.m; i++) {
    for (int j = 0; j < C.n; j++) {
      CR[i][j] = C[i][j] + R[i][j];
    }
  }
  return CR;
}

struct Sample {
  random_device rd;
  mt19937 gen;

  Sample() : gen(rd()) {}

  Matrix norm_square_sample(Matrix& A, Matrix& B, size_t no_samples) {
    assert(A.n == B.m && no_samples > 0);

    Matrix CR(A.m, B.n);
    Matrix A_T = A.T();
    A_T.compute_norms();
    Matrix B_cpy = B;
    B_cpy.compute_norms();

    int k = A.n;
    vector<float> Probs = Prob(A_T.norms, B_cpy.norms, k);
    discrete_distribution<size_t> dist(Probs.begin(), Probs.end());

    for (size_t sample = 0; sample < no_samples; sample++) {
      size_t idx = dist(gen);
      float scale = 1.0f / (static_cast<float>(no_samples) * Probs[idx]);
      const vector<float>& c = A_T[idx];
      const vector<float>& r = B[idx];
      Matrix R_1 = outer_product(c, r);
      for (int i = 0; i < CR.m; i++) {
        for (int j = 0; j < CR.n; j++) {
          CR[i][j] += scale * R_1[i][j];
        }
      }
    }
    return CR;
  }
};

int main(){
  ios::sync_with_stdio(0);
  cin.tie(0);

  Matrix A(3, 3);
  A.M = {
      {1.5f, 2.0f, -1.0f},
      {0.5f, -3.0f, 4.0f},
      {2.0f, 1.0f, 0.5f}
  };

  Matrix B(3, 3);
  B.M = {
      {1.0f, 1.5f, -0.5f},
      {0.0f, -2.5f, 3.5f},
      {2.5f, 0.5f, 1.0f}
  };

  Matrix AB = A * B;
  cout << "Actuall multiplication = " << '\n';
  AB.print();

  Sample s;
  for (size_t no_samples: {10, 100, 1000, 10000}) {
    Matrix CR = s.norm_square_sample(A, B, no_samples);
    cout << '\n';
    cout << "Number of samples = " << no_samples << '\n';
    cout << "Sampled matrix = " << '\n';

    CR.print();
    cout << '\n';

    cout << "Error: CR - AB = " << frobenius_diff_sq(AB, CR) << '\n';
  }
  return 0;
}
