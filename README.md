# Shaman (Julia edition)

Shaman is a method, based on type overloading, to measure the numerical error of a computation.
Julia is a programming language focused on numerical computing.

Due to its dynamic nature and to the care given to generic implementations, Julia is a perfect fit for Shaman.

## Installation

```
] add https://gitlab.com/numerical_shaman/shaman_julia
```

## Example

Shaman defines the types `SFloat16`, `SFloat32`, `SFloat64` and `SFloat128` that
can be used as regular floating point numbers and are aware of rounding errors.

```
julia> x = [1.0, 1e10, -1e10]
3-element Array{Float64,1}:
  1.0
  1.0e10
 -1.0e10

julia> sum(Float64.(x))
1.0

julia> sum(Float32.(x))
0.0f0

julia> using Shaman
[ Info: Precompiling Shaman [dffee4b9-947b-4de9-9b0b-eb10db05c99f]

julia> sum(SFloat64.(x))
1.00000000000000000e+00

julia> sum(SFloat32.(x))
~numerical-noise~

julia> sum(SFloat32.(x)) |> corrected_value
1.0
```

## TODO

- add BLAS functions (gemv!, etc)
- add missing functions (use a macro to generate wrapper for most mathematical function ?)
- add more tests (conjugate gradient and other linear algebra methods would be nice)
- explore combinaison of Shaman+gradient descent on the error
- tagged error ?
