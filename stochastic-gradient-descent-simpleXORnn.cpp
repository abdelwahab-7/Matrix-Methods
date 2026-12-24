#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include <cppad/cppad.hpp>
#include <linalg.hpp>

using namespace std;


using ADScalar = CppAD::AD<double>;


Vector<ADScalar> sigmoid(const Vector<ADScalar>& net) {
  Vector<ADScalar> f(net.n);
  for (int i = 0; i < net.n; i++) {
    f[i] = 1 / (1 + CppAD::exp(-net[i]));
  }
  return f;
}

ADScalar loss(const Vector<ADScalar>& labels, const Vector<ADScalar>& outputs) {
  assert(labels.n == outputs.n);
  ADScalar l = 0.0;
  for (int i = 0; i < labels.n; i++) {
    l += 0.5 * (labels[i] - outputs[i]) * (labels[i] - outputs[i]);
  }
  return l;
}

// network of 1 hidden layer, 2 inputs 3 hidden neurons in the hidden layer, 1 output
// W_3x2 -> 2x1

struct NN {
  int n;
  int d;
  int num_layes;
  vector<int> num_neorons;
  vector<Matrix<ADScalar>> layers;
  vector<Vector<ADScalar>> outputs;
  vector<Vector<ADScalar>> bias;
  Matrix<double> data;
  Vector<Vector<ADScalar>> labels;

  int P = 0;
  CppAD::ADFun<double> tape;

  NN(int n, int d, vector<int> neurons) : n(n), d(d), num_layes(neurons.size()), num_neorons(neurons), data(n, d), labels(n) {
    int c = num_neorons.back();
    for (int i = 0; i < n; i++) {
      labels[i] = Vector<ADScalar>(c);
    }

    mt19937 rng(42);
    for (int i = 0; i + 1 < num_layes; i++) {
      layers.emplace_back(num_neorons[i + 1], neurons[i]);
      bias.emplace_back(num_neorons[i + 1]);
      outputs.emplace_back(num_neorons[i + 1]);

      P += num_neorons[i + 1] * num_neorons[i] + num_neorons[i + 1];

      // xavier intialization
      double limit = sqrt(6.0 / (num_neorons[i + 1] + num_neorons[i]));
      uniform_real_distribution<double> dist(-limit, limit);
      Matrix<ADScalar>& W = layers.back();
      Vector<ADScalar>& b = bias.back();
      for (int row = 0; row < num_neorons[i + 1]; row++) {
        for (int col = 0; col < num_neorons[i]; col++) {
          W[row][col] = ADScalar(dist(rng));
        }
        b[row] = ADScalar(0.0);
      }
    }
    record_tape();
  };

  Vector<ADScalar> predict_small(int i) {
    Vector<ADScalar> O(d);
    for (int k = 0; k < d; k++) {
      O[k] = data[i][k];
    }
    for (int j = 0; j < num_layes - 1; j++) {
      Matrix<ADScalar>&W = layers[j];
      Vector<ADScalar>&b = bias[j];
      O = sigmoid((W * O) + b);

      outputs[j] = O;
    }
    return O;
  }

  ADScalar forward_small(int i) {
    Vector<ADScalar> O = predict_small(i);
    return loss(labels[i], O);
  }
ADScalar forward() {
    ADScalar total = 0.0;
    for (int i = 0; i < n; i++) {
      total += forward_small(i);
    }
    return total / n;
  }

  vector<double> pack_parameters() const {
    vector<double> theta;
    theta.reserve(P);

    for (int l = 0; l < num_layes - 1; l++) {
      const auto& W = layers[l];

      for (int i = 0; i < W.m; i++) {
        for (int j = 0; j < W.n; j++) {
          theta.push_back(CppAD::Value(W[i][j]));
        }
      }
      for (const auto& b : bias[l].v) {
        theta.push_back(CppAD::Value(b));
      }
    }
    assert(static_cast<int>(theta.size()) == P);
    return theta;
  }

  void unpack_parameters(const vector<double>& theta) {
    assert(static_cast<int>(theta.size()) == P);
    int k = 0;
      for (int l = 0; l < num_layes - 1; l++) {
        auto&W = layers[l];
        for (int i = 0; i < W.m; i++) {
          for (int j = 0; j < W.n; j++) {
            W[i][j] = ADScalar(theta[k++]);
          }
        }
        for (auto& b : bias[l].v) {
          b = ADScalar(theta[k++]);
        }
      }
  }
  
  void record_tape() {
    const int c = num_neorons.back();

    vector<double> theta = pack_parameters();

    CppAD::vector<ADScalar> ax(P);
    CppAD::vector<ADScalar> adynamic(d + c);

    for (int k = 0; k < P; k++) {
      ax[k] = theta[k];
    }
    for (int k = 0; k < d + c; k++) {
      adynamic[k] = 0.0;
    }
    CppAD::Independent(ax, adynamic);

    int k = 0;
    for (int l = 0; l < num_layes - 1; l++) {
      auto& W = layers[l];
      for (int i = 0; i < W.m; i++) {
        for (int j = 0; j < W.n; j++) {
          W[i][j] = ax[k++];
        }
      }
      for (auto &b : bias[l].v) {
        b = ax[k++];
      }
    }
    assert(k == P);

    Vector<ADScalar> O(d);
    for (int j = 0; j < d; j++) {
      O[j] = adynamic[j];
    }
    Vector<ADScalar> Y(c);

    for (int j = 0; j < c; j++) {
      Y[j] = adynamic[d + j];
    }

    for (int l = 0; l < num_layes - 1; l++) {
      O = sigmoid((layers[l] * O) + bias[l]);
    }

    CppAD::vector<ADScalar> ay(1);
    ay[0] = loss(Y, O);

    tape.Dependent(ax, ay);

    unpack_parameters(theta);
  }

  void load_dynamic (int i, CppAD::vector<double>& dynamic) const {
    assert(i >= 0 && i < n);

    const int c = num_neorons.back();
    assert(static_cast<int>(dynamic.size()) == d + c);

    for (int j = 0; j < d; j++) {
      dynamic[j] = data[i][j];
    }
    for (int j = 0; j < c; j++) {
      dynamic[d + j] = CppAD::Value(labels[i][j]);
    }
  }

  // mini-batch SGD
  void train(int epochs, int batch_size, double alpha) {
    assert(epochs > 0 && batch_size > 0 && alpha > 0);
    vector<double> theta = pack_parameters();

    CppAD::vector<double> point(P);

    for (int k = 0; k < P; k++) {
      point[k] = theta[k];
    }

    CppAD::vector<double> dynamic(d + num_neorons.back());

    CppAD::vector<double> seed(1);
    seed[0] = 1.0;

    vector<int> indices(n);
    iota(indices.begin(), indices.end(), 0);

    mt19937 rng(123);

    for (int epoch = 0; epoch < epochs; epoch++) {
      shuffle(indices.begin(), indices.end(), rng);

      for (int start = 0; start < n; start += batch_size) {
        int end = min(start + batch_size, n);
        int b = end - start;

        vector<double> grad_sum(P, 0.0);

        for (int j = start; j < end; j++) {
          int i = indices[j];

          load_dynamic(i, dynamic);
          tape.new_dynamic(dynamic);

          tape.Forward(0, point);

          auto grad = tape.Reverse(1, seed);

          assert(static_cast<int>(grad.size()) == P);

          for (int k = 0; k < P; k++) {
            grad_sum[k] += grad[k];
          }
        }
        for (int k = 0; k < P; k++) {
          point[k] -= alpha * grad_sum[k] / b;
        }
      }
      for (int k = 0; k < P; k++) {
        theta[k] = point[k];
      }
      unpack_parameters(theta);
      if (epoch == 0 || (epoch + 1) % 25 == 0) {
        cout << "Epoch : " << epoch + 1 << "|Average loss "  << CppAD::Value(forward()) << '\n';
      }
    }
  }
};

int main() {
  NN net(4, 2, {2, 2, 1});
  double X[4][2] = {
    {0, 0},
    {0, 1},
    {1, 0},
    {1, 1}
  };

  double Y[4] = {0, 1, 1, 0};

  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 2; j++) {
        net.data[i][j] = X[i][j];
    }
    net.labels[i][0] = Y[i];
  }
  cout << "Parameters: " << net.P << '\n';
  cout << "Initial loss: "
       << CppAD::Value(net.forward())
       << '\n';

  net.train(5000, 4, 0.5); // no of epochs, batch_size, step_size

  cout << "Final loss: "
       << CppAD::Value(net.forward())
       << '\n';

  for (int i = 0; i < 4; i++) {
    auto prediction = net.predict_small(i);
    cout << X[i][0] << " XOR " << X[i][1]
         << " = "
         << CppAD::Value(prediction[0])
         << '\n';
  }
    return 0;
}

