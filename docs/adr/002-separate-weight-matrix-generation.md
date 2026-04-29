# Separate Weight Matrix Generation

# Status 
Accepted

## Context
We want to be able to flexibly generate the recurrent weight matrix W_rec from statistical distributions. Ultimately, we will want to derive those distributions from connectome data--for example, the weights might be derived directly from the conectome and the signs of each neuron might be probabalistically generated based on the neuron class (some are hardcoded, others are drawn from a distribution). Then we also apply specral scaling. 

We have to decide whether we want the generating function to be inside the ESN class so that it is something that happens when instantiating the ESN, or a separate function that generates W_res and is passed to the generation of the ESN. 

The RC Bootcamp tutorial does it inside the ESN definition function. 

## Decision
To start, I am focusing on creating W_res via a dedicated function and then passing it to the ESN as a parameter. For me, this more clearly matches the separation of:
- Using the connectome to derive structural info for W_res (done in W_res generation function)
- Then using the connectome to derive dynamical info the RC, including plasticity of W_res, cell-type specific update functions, etc.

We can always add back W_res to the RC definition later by implimenting it as a method fo the RC class. 

## Consequences
This is minimally consequential from a code perspective, but it does drive the experimental thinking towards a 2-part construction of the RC--first structure, then function. 