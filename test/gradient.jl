# Using automatic differentiation to find the worst input possible for a function
#using Pkg
#Pkg.add("IterativeSolvers")
include("../shaman/shaman_nofloat.jl")
import Base: +, -, *, /
using Zygote
using Zygote: @adjoint

#------------------------------------------------------------------------------
# Operations to avoid error due to Nothing gradient

x + y::Nothing = x
x::Nothing + y = y
x - y::Nothing = x
x::Nothing - y = -y
x * y::Nothing = zero(x)
x::Nothing * y = zero(y)
x::Nothing / y = zero(y)

# d(error)/d(x+y) = 1 (with discontinuities) => d(error)/d(x) = d(error)/d(x+y) * d(x+y)/d(x) = 1*1 = 1
# (can be confirmed by plotting the error as a function of the sum)
# (note that this is always true for the error, the denominator can be any operation)
# (thus the derivative of an eft is the derivative of the original operation)
@adjoint ErrorfreeArithmetic.two_sum(x,y) = ErrorfreeArithmetic.two_sum(x, y), Δ -> (Δ[1]+Δ[2], Δ[1]+Δ[2])
@adjoint ErrorfreeArithmetic.two_prod(x,y) = ErrorfreeArithmetic.two_prod(x, y), Δ -> ( (Δ[1]+Δ[2])*y , (Δ[1]+Δ[2])*x )

# @adjoint function ErrorfreeArithmetic.two_sum(x,y)
#     (v,e) = ErrorfreeArithmetic.two_sum(x, y)
#     function back((dv,de))
#         if v == 0
#             dv, dv
#         else
#             cst = e / v
#             dv + cst*de, dv + cst*de
#         end
#     end
#     (v,e), back
# end

# @adjoint function ErrorfreeArithmetic.two_sum(x,y)
#     value = x + y
#     contrib_y  = value - x
#     error_y = y - contrib_y
#     contrib_x = value - contrib_y
#     error_x = x - contrib_x
#     error = error_x + error_y
#     function back((dv,de))
#         #cst_x = if (x == 0) 0.0 else (error_x/x) end
#         #cst_y = if (y == 0) 0.0 else (error_y/y) end
#         cst_x = if (value == 0) 0.0 else (error_x/value) end
#         cst_y = if (value == 0) 0.0 else (error_y/value) end
#         dv + de*cst_x, dv + de*cst_y
#     end
#     (value,error), back
# end

# function mysign(x)
#     if x >= 0.0
#         1.0
#     else
#         -1.0
#     end
# end
#
# @adjoint function ErrorfreeArithmetic.two_sum(x,y)
#     value = x + y
#     contrib_y  = value - x
#     error_y = y - contrib_y
#     contrib_x = value - contrib_y
#     error_x = x - contrib_x
#     error = error_x + error_y
#     function back((dv,de))
#         dv + de*mysign(error), dv + de*mysign(error)
#     end
#     (value,error), back
# end

# function myzero(x)
#     if x == 0.0
#         0.0
#     else
#         1.0
#     end
# end
#
# @adjoint function ErrorfreeArithmetic.two_sum(x,y)
#     value = x + y
#     contrib_y  = value - x
#     error_y = y - contrib_y
#     contrib_x = value - contrib_y
#     error_x = x - contrib_x
#     error = error_x + error_y
#     function back((dv,de))
#         dv + de*myzero(error_x), dv + de*myzero(error_y)
#     end
#     (value,error), back
# end
#
# Zygote.refresh()

#------------------------------------------------------------------------------
# Adam

const ϵ = 1e-8

function Base.zero(x::Tuple)
    0.0 .* x
end

mutable struct ADAM
  eta::Float64
  beta::Tuple{Float64,Float64}
  state::IdDict
end

ADAM(η = 0.001, β = (0.9, 0.999)) = ADAM(η, β, IdDict())

function apply!(o::ADAM, x, Δ)
  η, β = o.eta, o.beta
  mt, vt, βp = get!(o.state, x, (zero(x), zero(x), β))
  mt = β[1] .* mt .+ (1 - β[1]) .* Δ
  vt = β[2] .* vt .+ (1 - β[2]) .* (Δ .* Δ)
  mt_debiased = mt  ./ (1 - βp[1])
  vt_debiased = vt ./ (1 - βp[2])
  Δ = mt_debiased .* η ./ (ϵ .+ sqrt.(vt_debiased))
  o.state[x] = (mt, vt, βp .* β)
  return Δ
end

#------------------------------------------------------------------------------
# Optimizer loop

function logspace(x)
    sign(x) * log1p(abs(x))
end

function exponentialSpace(x)
    sign(x) * expm1(abs(x))
end

function differentiable_reliable_digits(x::SNum{T}) where T
    #-log10(abs(x.error / x.value))
    #-(abs(x.error / x.value))
    #-abs(x.error)
    log10(abs(x.value)) - log10(abs(x.error))
end

# puts input in logspace, converts inputs to shaman types, run the function, outputs the number of significant digits
function wraps_objective(inputs, objective_function)
    inputs = SFloat64.(exponentialSpace.(inputs))
    output = objective_function(inputs)
    differentiable_reliable_digits(output)
    #reliable_digits(output)
end

# idem but uses genuine reliable digits function
function display_objective(inputs, objective_function)
    inputs = SFloat64.(exponentialSpace.(inputs))
    output = objective_function(inputs)
    reliable_digits(output)
end

function shaman_optimize(starting_point, objective_function, learning_rate=1e-1, iter_max=1000, should_minimize=true)
    float_objective_function = x -> wraps_objective(x, objective_function)
    x = logspace.(starting_point) # we put the input in logspace
    descent_direction = if (!should_minimize) 1.0 else -1.0 end
    println("Starting optimization...")
    println(exponentialSpace.(x), " -> ", display_objective(x,objective_function))
    optimizer = ADAM(learning_rate)
    for i in 1:iter_max
        # gets gradient
        gradient = Zygote.gradient(float_objective_function, x)[1]
        # applies gradient to value
        #step = learning_rate .* gradient
        step = apply!(optimizer, x, gradient)
        x = x .+ descent_direction .* step
        # displays at regular intervals
        if i % (iter_max ÷ 20) == 0
            println("step: ", step)
            println("[", i, "] ", exponentialSpace.(x), " -> ", display_objective(x,objective_function))
        end
    end
    println(exponentialSpace.(x), " -> ", display_objective(x,objective_function))
    println("Optimization done.")
    exponentialSpace.(x)
end

function small_test(starting_point, objective_function)
    float_objective_function = x -> wraps_objective(x, objective_function)
    x = logspace.(starting_point)
    optimizer = ADAM(1e-3)
    gradient = Zygote.gradient(float_objective_function, x)[1]
    #return apply!(optimizer, x, gradient)
    gradient
end

#------------------------------------------------------------------------------
# Minimal test

# using normal space instead of logspace has no sensible impact on the gradient
# using relative error instead of number of significnt digits turn it from huge to norml valued

function addTest((x,y))
    x + y
end

function prodTest((x,y))
    x * y
end

inputs = (0.3, 2.0)
small_test(inputs, addTest)
small_test(inputs, prodTest)
small_test(inputs, rumpTest)

#------------------------------------------------------------------------------
# Rump test

# proposed by Siegfried Rump (rump's royal pain)
# http://www.davidhbailey.com/dhbtalks/dhb-num-repro.pdf
function rumpTest((x,y))
    x2 = x*x
    y2 = y*y
    y4 = y2*y2
    y6 = y4*y2
    y8 = y4*y4
    333.75*y6 + x2*(11.0*x2*y2 - y6 - 121.0*y4 - 2.0) + 5.5*y8 + x/(2.0*y)
end

# minimize precision
inputs = (1.0/3.0, 2.0/3.0)
output = shaman_optimize(inputs, rumpTest, 1e-3, 10000, true)

# maximize precision
output = shaman_optimize(inputs, rumpTest, 1e-2, 1000, false)
