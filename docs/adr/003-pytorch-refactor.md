# Refactor into PyTorch with jaxtyping and einops

# Status 
Abondoned

## Context
Mostly just practicing matrix operations and trying to learn how to use jaxtyping and einops to make code easier to follow. Reimplementing with PyTorch tensors while I do this is just icing on top since it will allow for future GPU acceleration and potentially gradients if I want later. 

## Decision
- Working on a new branch called pytorch-refactor
- Need to handle the random number generation well as I do this, which is good practice. 
    - First pass, keep all numpy random number generation then convert to tensors with torch.from_numpy()
    - Second pass, regenerate all random number generators with a Pytorch native RNG and update the baseline

## Consequences
This will be a big change in that everything will be PyTorch tensors and I will have to regenerate the baseline results for the refactor. 