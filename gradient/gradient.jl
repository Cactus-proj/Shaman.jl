# Using automatic differentiation to find the worst input possible for a function
#using Pkg
#Pkg.add("IterativeSolvers")
include("../shaman/shaman_nofloat.jl")
import Base: +, -, *, /
using Zygote
using Zygote: @adjoint

#------------------------------------------------------------------------------
# Operations to avoid error due to Nothing gradient

# https://github.com/FluxML/Zygote.jl/blob/forwarddiff/src/lib/forward.jl
# https://github.com/FluxML/Zygote.jl/pull/510
# Note: using SNum as a representation incurs the risk of counting numerical error as a gradient
# we might use duals as a representation to store our two gradient terms

@adjoint function SNum{T}(value, error) where T
    SNum{T}(value, error), ḋ -> (ḋ.error, ḋ.value)
end

@adjoint Zygote.literal_getproperty(d::SNum{T}, ::Val{:error}) where T = d.error, ṗ -> (SNum{T}(ṗ, 0),)

@adjoint Zygote.literal_getproperty(d::SNum{T}, ::Val{:value}) where T = d.value, ẋ -> (SNum{T}(0, ẋ),)

@adjoint function ErrorfreeArithmetic.two_sum(x,y)
      value = x + y
      contrib_y  = value - x
      error_y = y - contrib_y
      contrib_x = value - contrib_y
      error_x = x - contrib_x
      error = error_x + error_y
      function back((dv,de))
          if (x == 0) || (y == 0)
              # then we have no numerical error
              dv, dv
          else
              # we pose d(error_+)/dx = error_x / |x|
              # meaning that we model the error due to an input as proportional to the input
              dv + (de*error_x)/abs(x), dv + (de*error_y)/abs(y)
          end
      end
      (value,error), back
end

@adjoint function ErrorfreeArithmetic.two_prod(x,y)
    value, error = ErrorfreeArithmetic.two_prod(x, y)
    function back((dv,de))
        dv*y, dv*x # ignores the error produced by the multiplication
    end
    (value,error), back
end

@adjoint function ErrorfreeArithmetic.div_rem(x,y)
    value, error = ErrorfreeArithmetic.div_rem(x, y)
    function back((dv,de))
        dv/y, dv*(-x/(y*y)) # ignores the error produced by the division
    end
    (value,error), back
end

#------------------------------------------------------------------------------
# Adam

const ϵ = 1e-8

function Base.zero(x::Tuple)
    0.0 .* x
end

mutable struct ADAM
  eta::Float64
  beta::Tuple{Float64,Float64}
  state
end

ADAM(η = 0.001, β = (0.9, 0.999)) = ADAM(η, β, nothing)

function apply!(o::ADAM, x, Δ)
  η, β = o.eta, o.beta
  mt, vt, βp = if (!isnothing(o.state)) o.state else (zero(x), zero(x), β) end
  mt = β[1] .* mt .+ (1 - β[1]) .* Δ
  vt = β[2] .* vt .+ (1 - β[2]) .* (Δ .* Δ)
  mt_debiased = mt  ./ (1 - βp[1])
  vt_debiased = vt ./ (1 - βp[2])
  Δ = mt_debiased .* η ./ (ϵ .+ sqrt.(vt_debiased))
  o.state = (mt, vt, βp .* β)
  return Δ
end

#------------------------------------------------------------------------------
# Rprop

function Base.:*(x::T, y::Nothing) where T
    0.0
end

function Base.sign(x::Nothing)
    sign(0.0)
end

mutable struct RPROP
  lr::Float64
  etas::Tuple{Float64,Float64}
  step_sizes::Tuple{Float64,Float64}
  state
end

RPROP(lr = 1e-2, etas = (0.5, 1.2), step_sizes = (1e-6, 50)) = RPROP(lr, etas, step_sizes, nothing)

function apply!(o::RPROP, x, grad)
  lr, (eta_min,eta_max), (step_min, step_max) = o.lr, o.etas, o.step_sizes
  step_size, grad_prev = if (!isnothing(o.state)) o.state else (lr .+ zero(x), zero(x)) end

  choose_eta = s -> if (s>0.0) eta_max elseif (s<0.0) eta_min else 1.0 end
  multiplicativ_factor = choose_eta.(grad_prev .* grad)

  # update stepsizes with step size updates
  step_size = clamp.(step_size .* multiplicativ_factor, step_min, step_max)

  # for dir<0, dfdx=0
  # for dir>=0 dfdx=dfdx
  zero_grad = (e,g) -> if (e == eta_min) 0.0 else g end
  grad = zero_grad.(multiplicativ_factor, grad)

  # update parameters
  step = sign.(grad) .* step_size
  o.state = (step_size, grad)
  return step
end

#------------------------------------------------------------------------------
# Optimizer loop

function logspace(x)
    sign(x) * log1p(abs(x))
end

function exponentialSpace(x)
    sign(x) * expm1(abs(x))
end

# puts input in logspace, converts inputs to shaman types, run the function, outputs the number of significant digits
function wraps_objective(inputs, objective_function)
    inputs = SFloat64.(exponentialSpace.(inputs))
    output = objective_function(inputs)
    return reliable_digits(output)
    #return log10(abs(output.value)) - log10(abs(output.error))
end

function shaman_optimize(starting_point, objective_function, learning_rate=1e-1, iter_max=1000, should_minimize=true)
    float_objective_function = x -> wraps_objective(x, objective_function)
    x = logspace.(starting_point) # we put the input in logspace
    descent_direction = if (!should_minimize) 1.0 else -1.0 end
    println("Starting optimization...")
    println(exponentialSpace.(x), " -> ", wraps_objective(x,objective_function))
    #optimizer = ADAM(learning_rate)
    optimizer = RPROP(learning_rate)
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
            println("[", i, "] ", exponentialSpace.(x), " -> ", wraps_objective(x,objective_function))
        end
    end
    println(exponentialSpace.(x), " -> ", wraps_objective(x,objective_function))
    println("Optimization done.")
    exponentialSpace.(x)
end

function small_test(starting_point, objective_function)
    float_objective_function = x -> wraps_objective(x, objective_function)
    x = logspace.(starting_point)
    Zygote.gradient(float_objective_function, x)[1]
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
inputs = (1e30, -1.0)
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
output = shaman_optimize(inputs, rumpTest, 1e-2, 1000, true)

# maximize precision
inputs = (77617, 33096)
output = shaman_optimize(inputs, rumpTest, 1e-3, 1000, false)
