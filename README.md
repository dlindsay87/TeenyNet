# TeenyNet
TeenyNet is a project meant to better understand a multilayer percptron (MLP).
It's written in C and uses avx2 which I didn't even know about until now (ok I still don't know about it).
MLPs are cool cuz they helped solve the XOR problem which a normal perceptron couldn't, since XOR is non-linear.
Also led a resurgence of backpropagation?
Much credit to the research by [Catbug88](https://pabloinsente.github.io/the-multilayer-perceptron).

**Use**

Create a training dataset of 2 features for a simple XOR problem, train, and then pass a test set.
You can also create a dataset that makes binary representations of numbers, then train it on their divisibilty by a modulo.
Sweet spot of neurons seems to be around 32. Learning rate is effective, meaning it is averaged over the number of samples.
All in all, it's kinda a convoluted solution and leaves much to be desired like:
- learning rate momentum
- batching
- hardware acceleration
- early stopping
- metrics and plotting
- layering and alternate activation functions
- speed

I'd stick with python.
