# Matrix Shape Convention

## Status
Accepted

## Context
To be consistent across data and reservoir mathematics, all matrix operations need to have the same convention around what rows and columsn mean--does A[i,j] mean connection from i to j or a connection from j to i? This has implications for the reseroir update math and Dale's law. 

## Decision
We are going to use the convention such that row i is all outgoing connections for neuron i and column j is all incoming connections for neuron j. Therefore A[i,j] = connection from i to j and the neuron update function becomes W.T @ x. W.T is pre-calculated in the ESN class as a contiguous array for efficiency. 

## Consequences
Need to keep track of W vs. W_T, esepcially when we start to add in plasticity so W and W_T are changing...