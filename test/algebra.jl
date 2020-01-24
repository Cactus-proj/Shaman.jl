using LinearAlgebra
include("../shaman/shaman.jl")

function luDecomposition(T)
    println("LU decomposition (", T, ")")
    A = T.([1 3 3 2;2 6 9 7; -1 -1 3 4])
    L,U,p = lu(A)
    print(L)
end
luDecomposition(Float64)
luDecomposition(SFloat64)
