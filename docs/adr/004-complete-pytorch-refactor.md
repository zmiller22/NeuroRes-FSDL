# Complete PyTorch Refactor

# Status 
Complete

## Context
Going to completely rebuild this from the bottom-up in PyTorch and use jaxtyping and einops. The goal is to make the desing more PyTorch native and make it super easy to swap out different input and readout layers, learners, etc. 

## Decision
- Working on a new branch called complete-pytorch-refactor
- To start, going to implement:
    - A `Context` @dataclass that standardizes the random seed, torch.dtype, and device so that models built from it will share everything
    - A `LinearInput(nn.Module)` class that implements a fully-connected linear input layer similar to the current `Linear` class. Going to give better options for bound as well (make it a list [a, b])
    - A `ESNReservoir(nn.Module)` class that generates a basic ESN with the same math as `ESN`. Can take in a weight matrix or take W=None and generate a weight matrix from the given parametes. 
    - A `LinearReadout(nn.Module)` class to calculate the linear regression with no regularization...
    - A `ESN(nn.Module)` class to combine a given set of input, reservoir, and readout layers and implement the forward method for training. 
    - Update the `weight_initializer` function to work with the new random number generation scheme
    - `spectral_radius` function remain the same
- Then I will redo scripts/basic-esn-narma.py with the following parameters adn confirm it performs under 0.2 MSE:
N,sr,a,p,ei,W_in_bound,W_in_bias,t_train,seed,nrmse
1000,0.95,0.9,0.1,0.5,0.05,0.1,2000,1234,0.092188
- Finally, I will rebuild test_baseline.py to match the updated basic-esn-narma.py script. 

## Consequences
This will be a big change that is basically a complete rebuild. The test_baseline.py script will stop working and need to be redone. 

The refactor is complete, and the test scrips have been updated and are working with new baselines. 