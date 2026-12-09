#include <bits/stdc++.h>
#include <cassert>
#include <stdexcept>
#include <type_traits>
#include <vector>
using namespace std;

using i64 = long long;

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
  const void print() {
    cout << "[";
    for (int i = 0; i < n; i++) {
      cout << v[i];
      if (i + 1 < n)
        cout << ", ";
    }
    cout << "]\n";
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
  Matrix& operator=(const Matrix& other) {
    if (this == &other) {
      return *this;
    }
    m = other.m;
    n = other.n;
    M = other.M;
    return *this;
  }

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

  Matrix Inv() {
    if (m != n) {
      throw runtime_error("Matrix is not square");
    }
    Matrix A = *this;
    Matrix Identity = Matrix(n, n);
    for (int i = 0; i < n; i++) {
      Identity[i][i] = 1.0f;
    }
    // eliminate so that we want to get it upper triangle pivot[i][j], c = 1 / a[i + 1][j].
    // (a[i + 1][j] * c  - a[i][i]), a[i][i] /= a[i][i];
    for (int i = 0; i < n; i++) {
      int pivot = i;
      for (int j = i + 1; j < n; j++) {
        if (abs(A[j][i]) > abs(A[pivot][i])) {
          pivot = j;
        }
      }

      if (abs(A[pivot][i]) < 1e-12) {
        throw runtime_error("Matirx is singular");
      }

      swap(A[i], A[pivot]);
      swap(Identity[i], Identity[pivot]);

      float norm = A[i][i];
      for (int j = 0; j < n; j++) {
        A[i][j]        /= norm;
        Identity[i][j] /= norm;
      }

      // Eliminate
      for (int k = 0; k < n; k++) {
        if (k == i) continue;
        float c = A[k][i];
        for (int j = 0; j < n; j++) {
          A[k][j]        -= c * A[i][j];
          Identity[k][j] -= c * Identity[i][j];
        }
      }
    }
    return Identity;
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

float difference_norm(const Vector& c, const Vector& r) {
  assert(c.n == r.n);
  float sum = 0.0f;
  for (int i = 0; i < c.n; i++) {
      float diff = c[i] - r[i];
      sum += diff * diff;
  }
  return sqrt(sum);
}

Matrix operator&(Vector& c, Vector& r) {
  assert(c.n != 0 && r.n != 0);
  int m = c.n;
  int n = r.n;
  Matrix R_1(m, n);
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      R_1[i][j] = c[i] * r[j];
    }
  }
  return R_1;
}

float operator*(Vector& r, Vector& c) {
  assert(r.n == c.n);
  float ans = 0.0f;
  for (int i = 0; i < r.n; i++) {
    ans += r[i] * c[i];
  }
  return ans;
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

Vector operator*(const Matrix& A, const Vector& x) {
  assert(A.n == x.n);
  Vector b(A.m);
  for (int i = 0; i < A.m; i++) {
    float sum = 0.0f;
    for (int j = 0; j < A.n; j++) {
      sum += A[i][j] * x[j];
    }
    b[i] = sum;
  }
  return b;
}

Vector operator+(const Vector& c, const Vector& r) {
  assert(c.n == r.n);
  Vector res(c.n);
  for (int i = 0; i < c.n; i++) {
    res[i] = c[i] + r[i];
  }
  return res;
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

Matrix operator-(const Matrix& C, const Matrix& R) {
  assert(C.m == R.m && C.n == R.n);
  Matrix CR(C.m, C.n);
  for (int i = 0; i < C.m; i++) {
    for (int j = 0; j < C.n; j++) {
      CR[i][j] = C[i][j] - R[i][j];
    }
  }
  return CR;
}

Vector operator-(const float n, Vector& v) {
  for (int i = 0; i < v.n; i++) {
    v[i] = n - v[i];
  }
  return v;
}
Vector operator-(Vector&v, const float n) {
  for (int i = 0; i < v.n; i++) {
    v[i] -= n;
  }
  return v;
}

Vector operator/(Vector&v, const float n) {
  for (int i = 0; i < v.n; i++) {
    v[i] /= n;
  }
  return v;
}

Vector operator*(const float n, Vector&v) {
  for (int i = 0; i < v.n; i++) {
    v[i] *= n;
  }
  return v;
}

Matrix operator-(const float n, Matrix& A) {
  for (int i = 0; i < A.m; i++) {
    for (int j = 0; j < A.n; j++) { 
      A[i][j] = n - A[i][j];
    }
  }
  return A;
}

Matrix operator-(Matrix& A, const float n) {
  for (int i = 0; i < A.m; i++) {
    for (int j = 0; j < A.n; j++) { 
      A[i][j] -= n;
    }
  }
  return A;
}

Matrix operator/(Matrix& A, const float n) {
  for (int i = 0; i < A.m; i++) {
    for (int j = 0; j < A.n; j++) { 
      A[i][j] /= n;
    }
  }
  return A;
}

Matrix operator*(const float n, Matrix& A) {
  for (int i = 0; i < A.m; i++) {
    for (int j = 0; j < A.n; j++) { 
      A[i][j] *= n;
    }
  }
  return A;
}




Vector rank_one_change(Matrix& A, Matrix& A_inv, Vector& b, Vector& u, Vector& v, float sign) {
  Vector x(A.m);
  // x =  A^-1 b + u(v^t x)
  // x = w + (alpha)z, alpha = v^t x;
  // alpha = v^t w / (1 - v^t z)
  // x = [A^-1 + A^-1 u v^t A^-1 / 1 - v^T A-1 u]b
  Matrix uv = u & v;
  Vector w = A_inv * b;
  Vector z = A_inv * u;
  float vz = v * z;

  Matrix top = ((A_inv * uv * A_inv));
  float bottom = 1 - sign * vz;

  Matrix low_change_inverse = top / bottom;
  Matrix sum = A_inv + (sign * low_change_inverse);

  x = sum * b;
  return x;
}


Vector rank_k_change(Matrix& A, Matrix& A_inv, const Matrix I, Vector& b, Matrix& U, Matrix& V_T, float sign) {
  Vector x(A.m);
  // x = A^-1 b + A^-1 U V^t x
  // x = w + Z (alpha) , alpha = V^t x
  // x = [A^-1 + A^-1 V (I - V^t A^-1 U)^-1 V^t A^-1]b
  Matrix Z = A_inv * U;
  Matrix left = A_inv * U;
  Matrix V_TZ = V_T * Z;
  Matrix middle = (I - sign * V_TZ).Inv();
  Matrix right = V_T * A_inv;

  Matrix sum = A_inv + sign * left * middle * right;

  x = sum * b;
  return x;
}



int main(){
  ios::sync_with_stdio(0);
  cin.tie(0);

  Matrix A(3, 3);
  A.M = {
      {2.0f, 1.0f, 1.0f},
      {1.0f, 3.0f, 2.0f},
      {3.0f, 1.0f, 4.0f}
  };
  Matrix A_T = A.T();
  Matrix A_inv = A.Inv();

  Vector b(3);
  b.v = {8.0f, 13.0f, 17.0f};

  Matrix I(2, 2);
  for (int i = 0; i < 2; i++) {
    I.M[i][i] = 1.0f;
  }

  Matrix C(3, 3); // 3 observations
  C.M = {
      {1.0f, 2.0f, 1.0f},
      {2.0f, 4.0f, 2.0f},
      {1.0f, 1.0f, 3.0f}
  };

  Vector d(3);
  d.v = {5.0f, 10.0f, 7.0f};

  Vector h = A_T * b;
  Vector h_new = h + (C.T() * d);


  Matrix U(3, 2);
  U.M = {
      {sqrt(5.0f), 1.0f},
      {2.0f * sqrt(5.0f), 1.0f},
      {sqrt(5.0f), 3.0f}
  };

  Matrix V_T(2, 3);
  V_T.M = {
      {sqrt(5.0f), 2.0f * sqrt(5.0f), sqrt(5.0f)},
      {1.0f, 1.0f, 3.0f}
  };

  Matrix G = A_T * A;
  Matrix G_inv = G.Inv();

  Vector x_new = rank_k_change(G, G_inv, I, h_new, U, V_T, -1.0f);

  Matrix G_new = G + C.T() * C;
  Matrix G_new_inv = G_new.Inv();

  Vector x_direct = G_new_inv * h_new;

  x_direct.print();
  x_new.print();

  return 0;

}
