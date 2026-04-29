# Experiments Log

Chronological log of experiments, hypothesis, and what I learned. 


## 2026-04-10 - Grid search of vanilla ESN on NARMA-10
**status**: In Progress

**Overview** 
Doing grid search over vanilla ESN on NARMA-10 data. Goal is to find parameters that result in an NRMSE < 0.2, which would indicate solid performance. Parameter search selected from a combination of my hand-testing and parameter sweep graphs from the RC Bootcamp tutorial I have been working through. 

param_grid = {
    "N":           [100, 200, 300, 400, 500, 1000],
    "sr":          [0.8, 0.85,0.9, 0.95],
    "a":           [1.0, 0.9, 1.1],
    "p":           [0.1, 0.15, 0.2],
    "ei":          [0.5, 0.9],
    "W_in_bound":  [0.05, 0.1, 0.15, 0.2],
    "W_in_bias":   [0.0, 0.05, 0.1],
    "t_train":     [2000],
    "seed":        [1234],
}

**Result**
First, the RC is extremely sensitive to these parameters... and it seems to be more sensitive as the number of nodes grows. Second, some research tells me that adding regularization to the linear regression readout will help with scaling to more nodes. 

For parameters, there was a clear set that did the best, which you can see from the top ten below. Being significantly below baseline (0.2) tells me that this ESN library works pretty good. Interesting that EI balance is always 0.5 rather than 0.8, but I suppose that is likely because biologically inhibitory neurons tend to have more synapses than excitatory ones. Also, the bias numbers match about what I expected from RC Bootcamp. 

N,sr,a,p,ei,W_in_bound,W_in_bias,t_train,seed,nrmse
1000,0.95,0.9,0.1,0.5,0.05,0.1,2000,1234,0.092188
1000,0.9,0.9,0.1,0.5,0.05,0.1,2000,1234,0.097636
1000,0.9,1.0,0.1,0.5,0.05,0.1,2000,1234,0.099792
1000,0.95,1.0,0.1,0.5,0.05,0.1,2000,1234,0.100121
1000,0.85,0.9,0.1,0.5,0.05,0.1,2000,1234,0.104658
1000,0.9,0.9,0.1,0.5,0.05,0.05,2000,1234,0.106477
1000,0.85,1.0,0.1,0.5,0.05,0.1,2000,1234,0.107353
1000,0.95,0.9,0.1,0.5,0.05,0.05,2000,1234,0.107920
1000,0.8,0.9,0.1,0.5,0.05,0.1,2000,1234,0.110407
1000,0.85,0.9,0.1,0.5,0.05,0.05,2000,1234,0.111299

## 2026-04-09 - Baseline testing of vanilla ESN implementation
**Status:** Done

**Overview:**
Followed the rc-bootcamp guide to implement a vanilla ESN and testd on their NRMSE example to confirm performance parity. 

**Result:**
Using close to default parameters with the same number of nodes gives a very similar total loss and prediction curve to their example. Altering parameters mostly makes performance worse, but I just did this randomly. Overall this gives me confidence that the ESN implementation is correct and ready for modularization and princpled parameter exploration. 