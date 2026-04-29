
- Add a very light testing suite? Going to focus on mathematical property tests...
    - Dale's law for recurrent matrices
    - Spectral radius of W after normalization is approximately rho
    - Construct ESN reservoir with 0 insital state and confrim it stays 0   with 0 input
- Refactor using einops and jaxtyping for readability and practice
- Add a method for selecting subset of reservoir neurons for input and subset of reservoir neurons for output (unsure if I want to change and test the linear class in a new branch of if I want to just add a new one)
    - This is going to require some design thought... because it will flow down into everything else... 
- Add grid search functionality for NARMA benchmarking, adopted from esn-narma-experiments.py
    - Want do do this after subset neuron selection to ensure compatability
- Add intrinsic plasticity
- Add basic synaptic plasticity


# Later
- Optimize with scipy sparse matrices for faster running RCs
- Neuron-specific plasticity
- Closed-loop conrol
