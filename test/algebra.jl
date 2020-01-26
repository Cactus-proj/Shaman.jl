using LinearAlgebra
using Random
using Statistics
include("../shaman/shaman.jl")

function luDecomposition(T)
    println("LU decomposition (", T, ")")
    # fix seed for reproductibility
    Random.seed!(42)
    # one would need to define a sample in order to make shaman random compatible
    A = rand(T, (200,200))
    # LU decomposition with or without pivot
    F = lu(A)
    println("with pivot:\t", mean(F.U))
    F = lu(A, Val(false))
    println("without pivot:\t", mean(F.U))
    println("(result might be different due to permutation but precision should be lower)")
end
luDecomposition(Float64)
luDecomposition(SFloat64)
