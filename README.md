# Shaman (Julia edition)

Shaman is a method, based on type overloading, to measure the numerical eror of a computation.
Julia is a programming language focused on numerical computing.

Due to its dynamic nature and to the care given to generic implementations, Julia is a perfect fit for Shaman.

## TODO

- add BLAS functions (gemv!, etc)
- add missing functions (use a macro to generate wrapper for most mathematical function ?)
- add more tests (conjugate gradient and other linear algebra methods would be nice)
- explore combinaison of Shaman+gradient descent on the error
- tagged error ?
