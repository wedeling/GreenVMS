# GreenVMS


# GreenVMS

**Analytical Element Green's Functions and Iterative Small-Scale Reconstruction in the Variational Multiscale Method**

This repository contains the Python implementation and Jupyter notebook accompanying the research article *Analytical Element Green's Functions and Iterative Small-Scale Reconstruction in the Variational Multiscale Method*, by Wouter N. Edeling and Giovanni Ghisalberti.

The code is intended to reproduce the analytical and numerical results presented in the article.

## Overview

The Variational Multiscale (VMS) method provides a systematic framework for modelling the influence of unresolved scales in numerical solutions of partial differential equations. Central to this approach is the fine-scale Green's function, which relates the unresolved scales to the residual of the resolved problem.

In this work, we investigate Green's-function-based VMS closures for the one-dimensional forced Burgers' equation. Rather than assuming elementwise constant advection velocities, we derive an analytical element Green's function for **elementwise linear advection**, allowing spatial variations of the resolved velocity to be incorporated into the fine-scale model.

The repository includes implementations of:

- **Analytical element Green's functions:** General integral representations and closed-form expressions for elementwise linear advection.
- **Asymptotic approximations:** Numerically stable approximations for large transformed coordinates and the high-Reynolds-number limit.
- **Stabilization parameters:** Classical and newly derived scalar $\tau$ models.
- **Fine-scale reconstruction:** Reconstruction of unresolved velocity fields from the element Green's function.
- **Iterative enrichment:** Successive refinement of the advection velocity using reconstructed fine scales.
- **Closure-equivalent modelling:** Polynomial projections of the fine scales that preserve the spatial moments relevant to the VMS closure.
- **Two-way coupled VMS simulations:** Comparisons of scalar stabilization, full Green's-function reconstruction, and localized closure strategies.

## Reproducing the results

The accompanying Jupyter notebook reproduces the figures and numerical experiments presented in the article, including comparisons with high-resolution reference solutions.

To explore the results, open the notebook in JupyterLab or Jupyter Notebook and execute the cells sequentially.

The numerical experiments include both **one-way reconstruction**, where the resolved velocity is prescribed from reference data, and **two-way coupled simulations**, where the resolved solution is computed using the VMS closure.

## Main findings

The numerical experiments demonstrate that accounting for elementwise linear advection and preserving closure-relevant spatial information can substantially improve resolved-scale accuracy compared with conventional scalar stabilization.

In particular, the full Green's-function closure can be reproduced by a linear projection of the fine scales that preserves their zeroth and first spatial moments. Furthermore, applying the full Green's-function closure only in selected boundary elements achieves high accuracy at substantially reduced computational cost.

## Reference

W. N. Edeling and G. Ghisalberti, *Analytical Element Green's Functions and Iterative Small-Scale Reconstruction in the Variational Multiscale Method*.

If you use this code in your research, please cite the accompanying article.

## Authors

- Wouter N. Edeling — Centrum Wiskunde & Informatica (CWI), Amsterdam
- Giovanni Ghisalberti

## Contact

For questions or comments, please contact Wouter Edeling at [wouter.edeling@cwi.nl](mailto:wouter.edeling@cwi.nl).
