# DBDA
This is an implementation of the Double-Branch Dual-Attention Mechanism Network in PyTorch. The network architecture
and details were derived from this article: https://www.mdpi.com/2072-4292/12/3/582.

This implementation was used to help classify plants from hyperspectral imagery in the Gunnison Valley.

## Usage
The network parameters should be relatively straightforward and self-documenting. The loading of data obviously be different
for every hyperspectral dataset, but the `load_spectra.py` serves as an example of how the data should be formatted. Once
the data is well formatted, the `train.py` file is responsible for running the network.
