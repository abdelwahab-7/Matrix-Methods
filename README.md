# MNIST Handwritten Digit Classification — C++ from Scratch

A fully connected neural network built in **C++** using my own `linalg.hpp` matrix/vector implementation and **CppAD** for automatic differentiation. This experiment trains with minibatch SGD on 10,000 MNIST images and evaluates on the separate 10,000-image test set.

## Architecture and training

| Item | Configuration |
| --- | --- |
| Network | `784 → 32 → 16 → 10` |
| Hidden activations | ReLU → ReLU |
| Output | Softmax (10 digit classes) |
| Training objective | Categorical cross-entropy (from logits) |
| Optimizer | Minibatch SGD with CppAD gradients |
| Training images | 10,000 |
| Test images | 10,000 |
| Epochs | 20 |
| Trainable parameters | **25,818** |

Each **28 × 28** grayscale image is flattened to 784 features and normalized to `[0, 1]`. Labels are one-hot encoded.

## Results

| Metric | Value |
| --- | ---: |
| Initial training cross-entropy | `2.31345` |
| Final training cross-entropy | **`0.0405777`** |
| Correct test predictions | **9,382 / 10,000** |
| **Test accuracy** | **93.82%** |

### Training loss

| Epoch | Avg. cross-entropy | Epoch | Avg. cross-entropy |
| ---: | ---: | ---: | ---: |
| 1 | 0.480886 | 11 | 0.113755 |
| 2 | 0.363897 | 12 | 0.158215 |
| 3 | 0.324084 | 13 | 0.216084 |
| 4 | 0.259655 | 14 | 0.150370 |
| 5 | 0.201912 | 15 | 0.0635264 |
| 6 | 0.169609 | 16 | 0.125756 |
| 7 | 0.560558 | 17 | 0.107350 |
| 8 | 0.207850 | 18 | 0.0512335 |
| 9 | 0.158180 | 19 | 0.0590694 |
| 10 | 0.110869 | 20 | **0.0405777** |

The loss fluctuates between epochs (notably at epoch 7) but trends downward overall.

## Predictions on unseen test images

The examples below are **actual terminal ASCII renderings** of MNIST test images, using `@`, `#`, and `+` to represent pixel brightness. These are the original text illustrations, not generated plots or photographs.

### Digit 3 — Correct (77.2255%)

```text
                          ##@@##++++
                        ++@@@@@@@@@@##
                          ##@@@@@@@@@@@@
                            ++##@@@@@@@@@@
                                  @@@@@@@@
                                ##@@@@@@@@
                          ++##@@@@@@@@@@##
                    ++++@@@@@@@@@@@@@@##
                  ++@@@@@@@@@@@@@@##++
                  ++@@@@@@@@@@@@++
                    @@@@@@@@
                    ++@@@@@@@@
                      ##@@@@@@##
                        ##@@@@@@++
                          ##@@@@##
              ++##@@##++##@@@@@@@@
            ++@@@@@@@@@@@@@@@@@@@@
            ++@@@@@@@@@@@@@@@@@@++
              @@@@@@@@@@@@@@@@++
              ++@@@@@@##++
```

**Actual:** `3` · **Predicted:** `3` · **Predicted-class probability:** `77.2255%` · **Correct**

### Digit 2 — Correct (83.8569%)

```text
                        ++++++
                  ++##@@@@@@@@++
                @@@@@@@@@@@@@@++
              ++@@@@@@@@  @@@@++
                ######  ++@@@@++
                        @@@@@@++              ####
                      ++@@@@##                @@@@
                      ##@@@@++                @@##
                      @@@@@@                ##@@##
                  ++@@@@@@++                @@@@++
              ++@@@@@@@@@@@@                @@@@++
            ++@@@@@@@@@@@@@@##            ##@@##
            @@@@@@@@@@++++@@@@@@##++++++##@@@@++
          @@@@@@@@##      ##@@@@@@@@@@@@@@@@##
          @@@@@@##            ++##@@@@@@##++
          ++++
```

**Actual:** `2` · **Predicted:** `2` · **Predicted-class probability:** `83.8569%` · **Correct**

### Digit 1 — Correct (99.9864%)

```text
                                      ##@@++
                                    ##@@@@@@
                                    ##@@@@##
                                    @@@@@@++
                                  @@@@@@##
                                ##@@@@@@
                              ++@@@@@@++
                            ##@@@@@@##
                            @@@@@@@@##
                          ##@@@@@@##
                          @@@@@@@@
                      ++##@@@@@@++
                      ##@@@@@@##
                    ++@@@@@@@@
                    @@@@@@@@++
                  ++@@@@@@@@
                ++@@@@@@@@@@
                ##@@@@@@@@++
                @@@@@@##
```

**Actual:** `1` · **Predicted:** `1` · **Predicted-class probability:** `99.9864%` · **Correct**

### Digit 6 — Correct (99.9978%)

```text
                              ##@@##++
                          ++@@@@@@@@@@@@
                        ++@@@@@@++  ++@@##
                      ++@@@@@@++      ##++
                    ++@@@@@@++
                    @@@@@@
                  ++@@@@##
                  ##@@@@
                  @@@@@@
                  @@@@##
                ##@@@@    ++++++++++++
                ##@@@@++##@@@@@@@@@@@@@@##
                ##@@@@@@@@@@@@@@@@@@@@@@@@@@
                ++@@@@@@@@@@++++    ++##@@@@##
                  @@@@@@++              ##@@@@
                  ++@@@@##++            @@@@##
                    ##@@@@@@++        ##@@@@++
                      ##@@@@@@@@##@@@@@@@@##
                        ++@@@@@@@@@@@@@@##
                            ++##@@@@##++
```

**Actual:** `6` · **Predicted:** `6` · **Predicted-class probability:** `99.9978%` · **Correct**

> The percentages are the network's predicted Softmax probabilities, not guarantees of correctness. Only four selected predictions are shown; the reported **93.82% accuracy** was measured on all 10,000 test images.

## Implementation notes

- A configurable feedforward network using custom `Matrix<T>` and `Vector<T>` types.
- CppAD reverse-mode differentiation with the computation tape recorded once and per-image data supplied dynamically.
- Stable Softmax and cross-entropy via subtracting the maximum logit.
- Per-example gradient accumulation for minibatch SGD; **vectorized backpropagation** is a future performance improvement.
- Test images remain separate from training images.

**Next step:** optimize minibatch computations and benchmark the C++ implementation against vectorized CPU/GPU frameworks.
