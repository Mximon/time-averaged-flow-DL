0: boundary conditions for initialisation
constant: sets kinematic viscosity and turbulence model
system: 
- blockMeshDict: build mesh, run "blockMesh" to build mesh if the mesh files are gone or corrupted.
- fvSchemes/fvSolution: derivation schemes, wall function (if needed), number of correctors...
- decomposeParDict: parallelise task (if needed)
- controlDict: every other simulation param + define postProcessing variables (force_coeffs...)