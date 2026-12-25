#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include "mnist_idx_loader.hpp"

#include <cppad/cppad.hpp>
#include <linalg.hpp>

using namespace std;


using ADScalar = CppAD::AD<double>;

enum class Activation {
  Sigmoid,
  Tanh,
  ReLU,
  Linear,
  Softmax
};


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


ADScalar max_logit(const Vector<ADScalar>& z) {
  assert(z.n > 0);
  ADScalar m = z[0];
  for (int i = 1; i < z.n; i++) {
    m = CppAD::CondExpGt(z[i], m, z[i], m);
  }
  return m;
}

Vector<ADScalar> softmax(const Vector<ADScalar>& z) {
  Vector<ADScalar> p(z.n);
  ADScalar m = max_logit(z);
  ADScalar sum = 0.0;

  for (int i = 0; i < z.n; i++) {
    p[i] = CppAD::exp(z[i] - m);
    sum += p[i];
  }
  for (int i = 0; i < z.n; i++) {
    p[i] /= sum;
  }
  return p;
}


ADScalar cross_entropy_logits(const Vector<ADScalar>& z, const Vector<ADScalar>& y) {
  assert(z.n == y.n && z.n > 0);
  ADScalar m = max_logit(z);
  ADScalar sum_exp = 0.0;
  ADScalar target_score = 0.0;

  for (int i = 0; i < z.n; i++) {
    ADScalar shifted = z[i] - m;

    sum_exp += CppAD::exp(shifted);
    target_score += y[i] * shifted;
  }
  return CppAD::log(sum_exp) - target_score;
}

Vector<ADScalar> activate(const Vector<ADScalar>& z, Activation type) {
  if (type == Activation::Sigmoid)
    return sigmoid(z);
  if (type == Activation::Softmax)
    return softmax(z);
  if (type == Activation::Linear)
    return z;
  Vector<ADScalar> result(z.n);
  for (int i = 0; i < z.n; i++) {
    if (type == Activation::ReLU) {
        result[i] = CppAD::CondExpGt(
            z[i], ADScalar(0.0),
            z[i], ADScalar(0.0)
        );
      }
      else if (type == Activation::Tanh) {
        result[i] = CppAD::tanh(z[i]);
      }
  }
  return result;
}


// network of 1 hidden layer, 2 inputs 3 hidden neurons in the hidden layer, 1 output
// W_3x2 -> 2x1

struct NN {
  int n;
  int d;
  int num_layes;
  vector<int> num_neorons;
  vector<Activation> activ;
  vector<Matrix<ADScalar>> layers;
  vector<Vector<ADScalar>> outputs;
  vector<Vector<ADScalar>> bias;
  Matrix<double> data;
  Vector<Vector<ADScalar>> labels;

  int P = 0;
  CppAD::ADFun<double> tape;

  NN(int n, int d, vector<int> neurons, vector<Activation> activations = {}) : n(n), d(d), num_layes(neurons.size()), num_neorons(neurons), activ(activations), data(n, d), labels(n) {

    assert(n > 0 && d > 0);
    assert(num_layes >= 2);
    assert(num_neorons[0] == d);
    for (int neurons : num_neorons) {
      assert(neurons > 0);
    }
    if (activ.empty()) {
      activ.assign(num_layes - 1, Activation::Sigmoid);
    }
    assert(static_cast<int>(activ.size()) == num_layes - 1);
    for (int l = 0; l < num_layes - 2; l++) {
      assert(activ[l] != Activation::Softmax);
    }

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

  ADScalar loss_generic(const Vector<ADScalar>& x, const Vector<ADScalar>& y) const {
    if (activ.back() == Activation::Softmax) {
      auto z = forward_generic(x, true);
      return cross_entropy_logits(z, y);
    }
    auto prediction = forward_generic(x);
    return loss(y, prediction);
  }

  ADScalar dataset_loss_generic() const {
    ADScalar total = 0.0;
    for (int i = 0; i < n; i++) {
      Vector<ADScalar> x(d);
      for (int j = 0; j < d; j++)
        x[j] = data[i][j];

      total += loss_generic(x, labels[i]);
    }
    return total / n;
  }

  Vector<ADScalar> forward_generic(const Vector<ADScalar>& x, bool return_logits = false) const {
  assert(x.n == d);
  Vector<ADScalar> O = x;
  for (int l = 0; l < num_layes - 1; l++) {
    Vector<ADScalar> z =
        (layers[l] * O) + bias[l];

    bool last = (l == num_layes - 2);
    if (last && return_logits) {
      O = z;
    } else {
      O = activate(z, activ[l]);
      }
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

    CppAD::vector<ADScalar> ay(1);
    ay[0] = loss_generic(O, Y);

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
      if (epoch == 0 || (epoch + 1) % 1 == 0) {
        cout << "Epoch : " << epoch + 1 << "|Average loss "  << CppAD::Value(dataset_loss_generic()) << '\n';
      }
    }
  }

  Vector<ADScalar> predict_test(const Matrix<double>& X, int i) const {
    assert(X.n == d);
    assert(i >= 0 && i < X.m);
    Vector<ADScalar> O(d);
    for (int j = 0; j < d; j++) {
      O[j] = X[i][j];
    }
    for (int l = 0; l < num_layes - 1; l++) {
      O = sigmoid((layers[l] * O) + bias[l]);
    }
    return O;
  }

  void print_mnist_image(const Matrix<double>& X, int i) {
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
            double pixel = X[i][r * 28 + c];
            if (pixel > 0.7)
                cout << "@@";
            else if (pixel > 0.4)
                cout << "##";
            else if (pixel > 0.15)
                cout << "++";
            else
                cout << "  ";
        }
        cout << '\n';
    }
  }


};


int main() {
  const int n = 10000;
  const int d = 784;
  const int c = 10;
  const int test_n = 10000;

  NN net(
    n, d,
    {784, 32, 16, 10},
    {
      Activation::ReLU,
      Activation::ReLU,
      Activation::Softmax
    }
  );

  vector<int> train_labels(n);

  load_mnist_idx(
    "mnist/train-images-idx3-ubyte",
    "mnist/train-labels-idx1-ubyte",
    net.data,
    train_labels
  );

  for (int i = 0; i < n; i++) {
    for (int k = 0; k < c; k++) {
      net.labels[i][k] =
        (train_labels[i] == k) ? 1.0 : 0.0;
    }
  }

  cout << "Loaded " << n << " training images\n";
  cout << "Network parameters: " << net.P << '\n';

  cout << "Initial cross-entropy loss: "
       << CppAD::Value(net.dataset_loss_generic())
       << '\n';

  net.train(20, 64, 0.1);

  cout << "Final cross-entropy loss: "
       << CppAD::Value(net.dataset_loss_generic())
       << '\n';

  Matrix<double> test_data(test_n, d);
  vector<int> test_labels(test_n);

  load_mnist_idx(
    "mnist/t10k-images-idx3-ubyte",
    "mnist/t10k-labels-idx1-ubyte",
    test_data,
    test_labels
  );

  auto predict = [&](int i) {
    Vector<ADScalar> x(d);

    for (int j = 0; j < d; j++) {
      x[j] = test_data[i][j];
    }

    return net.forward_generic(x);
  };

  auto argmax = [&](const Vector<ADScalar>& p) {
    int predicted = 0;

    for (int k = 1; k < c; k++) {
      if (CppAD::Value(p[k]) >
          CppAD::Value(p[predicted])) {
        predicted = k;
      }
    }

    return predicted;
  };


  vector<int> indices(test_n);
  iota(indices.begin(), indices.end(), 0);

  mt19937 rng(2026);
  shuffle(indices.begin(), indices.end(), rng);

  const int examples = 8;

  cout << "\nRandom MNIST test predictions\n";

  for (int j = 0; j < examples; j++) {
    int i = indices[j];

    auto output = predict(i);
    int predicted = argmax(output);

    double probability =
      CppAD::Value(output[predicted]);

    cout << "\n==============================\n";

    net.print_mnist_image(test_data, i);

    cout << "\nActual digit:    " << test_labels[i];
    cout << "\nPredicted digit: " << predicted;
    cout << "\nPredicted class probability: "
         << probability * 100.0 << "%\n";

    if (predicted == test_labels[i]) {
      cout << "[CORRECT]\n";
    } else {
      cout << "[WRONG]\n";
    }
  }


  int correct = 0;

  for (int i = 0; i < test_n; i++) {
    auto output = predict(i);
    int predicted = argmax(output);

    if (predicted == test_labels[i]) {
      correct++;
    }
  }

  cout << "\n==============================\n";
  cout << "Correct predictions: "
       << correct << " / " << test_n << '\n';

  cout << "Test accuracy: "
       << 100.0 * correct / test_n
       << "%\n";

  return 0;
}

