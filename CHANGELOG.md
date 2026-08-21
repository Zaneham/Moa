# Changelog

## Unreleased

- NRT and arc-dpa displacement damage in Fortran, callable from C, with nothing feeding it yet.
- MF3/MT444 damage energy production read onto the master grid, flagged per nuclide since not every evaluation carries it.
- DPA card sets a displacement threshold and optional arc fits per material, and a damage tally scores against them.
- Materials asking for dpa over nuclides with no MT444 now say so rather than reporting a confident zero.
- DAMAGE card reads MT444 from a HEATR PENDF, since raw evaluations do not carry it and a PENDF is still ENDF-6.
- Build takes gfortran and links through it.

## 0.1.0

- Tests print in the order a PDS would list them.
- The Windows release build was looking in a different /tmp.
- Line endings pinned to LF so a Windows save stops flipping the tree.
- GPU=CPU backend runs the GPU kernel on the CPU, no card and no driver.
- GPU benchmarks: Flattop 91K p/s, 39x a single core, and Godiva at 422K p/s.
- Forest & Bird donation link, since the moa is extinct and the rest needn't be.
- Logo: a moa in atom orbits with kowhaiwhai patterns.
- Comment audit for stale references.
- Initial release: Monte Carlo neutron transport in C99.
