#using Pkg
#Pkg.add("IterativeSolvers")
using IterativeSolvers
using LinearAlgebra
using Random
using Statistics
include("../shaman/shaman.jl")

function luDecomposition(T, size=200)
    println("LU decomposition (", T, ")")
    Random.seed!(42) # fix seed for reproductibility
    # random input
    A = rand(T, (size,size))
    # LU decomposition with or without pivot
    F = lu(A)
    println("with pivot:\t", mean(F.U))
    F = lu(A, Val(false))
    println("without pivot:\t", mean(F.U))
    println("(result might be different due to permutation but precision should be lower)")
end
luDecomposition(Float64)
luDecomposition(SFloat64)

function conjugateGradient(T, size=200)
    println("Conjugate gradient (", T, ")")
    Random.seed!(42) # fix seed for reproductibility
    # random input
    A = rand(T, (size,size))
    A = A * transpose(A) # insure definit positive
    b = sum(A, dims=2)
    # solve linear system
    x, h = IterativeSolvers.cg(A,b)
    residual = norm(A*x - b) / norm(b)
    println("residual:\t", residual, " repr:\t", repr(residual))
    #println(result)
end
conjugateGradient(Float64)
conjugateGradient(SFloat64)
