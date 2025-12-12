# GLOW: TensorFlow 2 Implementation of Generative Flow with Invertible 1×1 Convolutions

![python 3](https://img.shields.io/badge/python-3-blue.svg)
![tensorflow 2](https://img.shields.io/badge/tensorflow-2-orange.svg)

![Example 1](assets/example_1.png)
![Example 2](assets/example_2.png)
![Example 3](assets/example_3.png)

This repository provides a **minimal, modular TensorFlow 2 implementation** of GLOW (Generative Flow with Invertible 1×1 Convolutions), a generative model that uses invertible neural networks to transform images to a normal distribution and vice versa. Based on the paper [GLOW: Generative Flow with Invertible 1×1 Convolutions](https://arxiv.org/pdf/1807.03039), this implementation builds upon the RealNVP architecture and provides exact likelihood computation through bijective transformations.

---

## Why This Repository?

Normalizing flows offer a compelling approach to generative modeling by deriving optimization from the exact prior distribution of images, unlike Variational Autoencoders (VAEs) or Generative Adversarial Networks (GANs). This implementation provides a **minimal, modular, and easily modifiable** version of GLOW in TensorFlow 2, making it accessible for research and experimentation.

### Key Features:
- **Invertible Neural Networks**: Uses bijective transformations to enable exact likelihood computation
- **TensorFlow 2 Compatibility**: Modernized from the original TensorFlow 1 implementation
- **Modular Design**: Easy to extend or modify for custom use cases
- **Training & Sampling**: Supports training on MNIST, CIFAR-10, and CIFAR-100 datasets with sampling capabilities
- **TensorBoard Integration**: Logs metrics (negative log-likelihood, latent mean/variance) during training
- **Temperature-Controlled Sampling**: Adjust sampling temperature to explore latent space diversity

---

## Background: When to Use GLOW?

GLOW is ideal for scenarios where:
- **Exact likelihood estimation** is required (e.g., density modeling)
- **Stable training** is preferred over adversarial methods (e.g., GANs)
- **Interpretability** of latent space is valuable (e.g., image interpolation)

Unlike VAEs (which approximate posteriors) or GANs (which rely on adversarial training), GLOW provides a **deterministic, invertible** mapping between data and latent space, making it suitable for tasks like:
- Image generation
- Latent space exploration
- Unsupervised feature learning

---

## Use Cases

1. **Image Generation**: Sample novel images from a learned distribution
2. **Latent Space Interpolation**: Explore smooth transitions between images
3. **Density Estimation**: Compute exact log-likelihoods for input data
4. **Research Prototyping**: Modify the architecture for custom normalizing flow experiments

---

## Quick Start

### 1. Install Dependencies
```bash
pip3 install -r requirements.txt
```

Requires:
- TensorFlow 2 (`tensorflow-gpu` recommended)
- `tqdm` (progress bars)
- `matplotlib` (visualization)
- `scipy` (utility functions)

### 2. Train the Model
```bash
python3 main.py --dataset cifar10 --k_glow 16 --l_glow 3 --img_size 32 --channel_size 3
```

- **Arguments**:
  - `--dataset`: `mnist`, `cifar10`, or `cifar100`
  - `--k_glow`: Number of blocks per layer (default: `16`)
  - `--l_glow`: Number of layers (default: `3`)
  - `--img_size`: Input image dimensions (default: `32`)
  - `--channel_size`: Input channels (default: `3`)

### 3. Sample Images
```bash
python3 sample.py --temp 0.7
```

- **Arguments**:
  - `--temp`: Sampling temperature (default: `1.0`)

---

## Detailed Usage

### Training
- **Checkpoints**: Weights are saved to `./checkpoints/weights` after each epoch
- **TensorBoard**: Logs metrics (negative log-likelihood, latent mean/variance) to `./logs/GLOW`
- **Augmentation**: Uses random rotations, shifts, and shearing for robustness
- **Visualization**: Generated images are saved to `./results/` during training

### Sampling
- **Temperature Control**: Adjust `--temp` to explore latent space diversity
- **Outputs**: Generated images are saved to `./results/`

### Pretrained Weights
Download pretrained CIFAR-10 weights:
```bash
wget https://github.com/samuelmat19/GLOW-tf2/releases/download/0.0.1/weights.h5
```

---

## Development Progress

### ✅ Implemented
- Core GLOW architecture (invertible layers, coupling layers, squeezing)
- Training pipeline with TensorBoard integration
- Sampling with temperature control
- Data augmentation for training robustness
- Checkpoint saving and loading

### 🚧 Future Improvements
- **Clean Project Structure**: Set up CI/CD pipelines
- **Documentation**: Expand tutorials and API references
- **Stability Analysis**: Address matrix invertibility issues during backpropagation
- **Additional Datasets**: Support for more image datasets
- **Performance Optimization**: Memory usage reduction for high-dimensional flows

---

## Limitations

- **Training Instability**: Matrix invertibility can cause numerical issues
- **Memory Usage**: High-dimensional flows may require GPU acceleration
- **Hyperparameter Sensitivity**: Performance depends on architecture choices
- **Dataset Constraints**: Currently optimized for 32x32 RGB images (CIFAR-10/100)

---

## Contributing

Contributions are welcome! Follow the "Fork & Pull" model:
1. Fork the repository
2. Clone locally and create a feature branch
3. Commit changes (`git commit -m "feat: your message"`)
4. Push to your fork and open a Pull Request

**Recognition**: All contributors will be acknowledged in the repository.

---

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
