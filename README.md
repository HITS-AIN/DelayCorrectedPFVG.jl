# DelayCorrectedPFVG.jl

## ℹ What is this?

It is a Julia implementation of a delayed corrected probabilistic flux variation gradient. Advantages over the [PVFG](https://github.com/HITS-AIN/ProbabilisticFluxVariationGradient.jl) include:

- It can deal with the presence of delays in the light curves.
- It can deal with irregularly sampled light curves.


## 💾 Installation

Apart from cloning, an easy way of using the package is the following:

1 - Add the registry [AINJuliaRegistry](https://github.com/HITS-AIN/AINJuliaRegistry)

2 - Switch into "package mode" with `]` and add the package with
```
add DelayCorrectedPFVG
```

## 🚀 An important note about performance

The present code relies in the background on the [Gaussian Process cross-correlation](https://github.com/HITS-AIN/GPCC.jl) model in order to obtain the most likely delays.
As it is a computationally intensive method, we recommend it to run it using multiple threads. We provide information [here](https://github.com/HITS-AIN/GPCC.jl?tab=readme-ov-file#-an-important-note-about-performance) on how to do this.

## ▶ How to simulate data

Method `simulatetwolightcurves` can be used to simulate data in 2 arbitrary (non-physical) bands:
```
using GPCC
tobs, yobs, σobs, truedelays = simulatetwolightcurves() # output omitted
```

For more details, please refer to the following [section](https://github.com/HITS-AIN/GPCC.jl?tab=readme-ov-file#-how-to-simulate-data) in package GPCC for the simulation of data.

## ▶ How to obtain posterior of scaling and shifting parameters



