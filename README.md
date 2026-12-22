# Micrograd

A minimal scalar-valued autograd engine built from scratch in Python, inspired by *Andrej Karpathy*.

## Overview

This project implements the core idea behind automatic differentiation using the *Chain Rule* of calculus, and uses it to implement **backpropagation** in neural networks from scratch, without relying on Deep Learning frameworks in Python.

## Features

- Scalar-valued computational graph, as used in PyTorch.
- Automatic differentiation used for backpropagation in neural networks.
- Gradient computation for network parameters using the automatic differentiation.
- Mathematical operations like add, subtract, multiply, divide, exponent, tanh, implemented from scratch with their corresponding backward pass implementations.
- From scratch implemenation of forward pass in the neural network.
- Neural Networks building blocks - Neuron, Layer, Multi-Layer Perceptron (MLP) using the autograd engine, to implement the forward pass.

## Tech Stack

- Python
- math library