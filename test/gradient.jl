# Using automatic differentiation to find the worst input possible for a function
#using Pkg
#Pkg.add("IterativeSolvers")
include("../shaman/shaman.jl")
using Zygote
using Zygote: @adjoint

# this might solve all my problems by not needing a particular modification of reliable_digits
#@adjoint Core.getfield(x::SNum{T}, s) where T =
#    (Core.getfield(x, s), delta -> if (s == :value) SNum{T}(delta, 0.0) else SNum{T}(0.0, delta) end)
#Zygote.refresh()

#------------------------------------------------------------------------------
# functions to convert gradient (of raw named tuple type) into proper SNums

function SNumOfGradient(x::NamedTuple)
    SNum(x.value, x.error)
end

function SNumOfGradient(x::Nothing)
    0.0
end

function SNumOfGradient(x)
    x
end

function differentiable_reliable_digits(x)
    reliable_digits(x)
end

@adjoint function differentiable_reliable_digits(x::SNum{T}) where T
    d, back = Zygote.pullback(reliable_digits, x)
    back2 = delta -> SNumOfGradient.(back(delta))
    (d, back2)
end

#------------------------------------------------------------------------------
# Objective function

function logspace(x)
    sign(x) * log1p(abs(x))
end

function exponentialSpace(x)
    sign(x) * expm1(abs(x))
end

# proposed by Siegfried Rump (rump's royal pain)
# http://www.davidhbailey.com/dhbtalks/dhb-num-repro.pdf
function rumpTest(x, y)
    x2 = x*x
    y2 = y*y
    y4 = y2*y2
    y6 = y4*y2
    y8 = y4*y4
    333.75*y6 + x2*(11.0*x2*y2 - y6 - 121.0*y4 - 2.0) + 5.5*y8 + x/(2.0*y)
end

# takes x,y in logspace, converts inputs to shaman types, run the function, outputs the number of significant digits
function objective_function(x, y)
    x = SFloat64(exponentialSpace(x))
    y = SFloat64(exponentialSpace(y))
    output = rumpTest(x, y)
    differentiable_reliable_digits(output)
end

#------------------------------------------------------------------------------
# optimization loop

const ϵ = 1e-8

mutable struct MADAM
  eta::Float64
  beta::Tuple{Float64,Float64}
  state::IdDict
end

ADAM(η = 0.001, β = (0.9, 0.999)) = ADAM(η, β, IdDict())

# https://github.com/FluxML/Flux.jl/blob/master/src/optimise/optimisers.jl
function apply!(o::ADAM, x, Δ)
  η, β = o.eta, o.beta
  mt, vt, βp = get!(o.state, x, (zero(x), zero(x), β))
  mt = β[1] * mt + (1 - β[1]) * Δ
  vt = β[2] * vt + (1 - β[2]) * Δ^2
  Δ =  mt / (1 - βp[1]) / (√(vt / (1 - βp[2])) + ϵ) * η
  o.state[x] = (mt, vt, βp .* β)
  return Δ
end

#----------

function optimize(learning_rate=1e-3, iter_max=1000000)
    # input such that we have 15 digits which is about the maximum
    # we put the input in logspace
    x = logspace(1.0/3.0)
    y = logspace(2.0/3.0)
    println("Starting optimization...")
    println(exponentialSpace(x), ' ', exponentialSpace(y), " -> ", objective_function(x, y))
    #optx = ADAM(learning_rate)
    #opty = ADAM(learning_rate)
    for i in 1:iter_max
        grads = gradient(objective_function, x, y)
        xgrad, ygrad = grads
        x -= learning_rate*xgrad.value
        y -= learning_rate*ygrad.value
        #x -= apply!(optx, x, xgrad.value)
        #y -= apply!(opty, y, ygrad.value)
        if i % (iter_max ÷ 100) == 0
            println("[", i, "] ", exponentialSpace(x), ' ', exponentialSpace(y), " -> ", objective_function(x, y))
        end
    end
    println(exponentialSpace(x), ' ', exponentialSpace(y), " -> ", objective_function(x, y))
    println("Optimization done.")
end

optimize(1e-3, 1000000)

# TODO test another target such as an LU decomposition
# TODO make code more general over problem: initial_position, evaluation_function, lerning_rate, nb_iter
