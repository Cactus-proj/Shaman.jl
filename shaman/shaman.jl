#using Pkg
#Pkg.add("ErrorfreeArithmetic")
#Pkg.add("DoubleFloats")
#Pkg.add("Format")
using DoubleFloats
using ErrorfreeArithmetic
using Format

#------------------------------------------------------------------------------
# Type definition

# references to define my float own type:
# https://github.com/ffevotte/StochasticArithmetic.jl/blob/master/src/sfloat.jl
# https://github.com/JeffreySarnoff/SingleFloats.jl/blob/master/src/math/Single32.jl

# encapsulate a number and its numerical error
struct SNum{T,PreciseT} <: AbstractFloat
    value :: T
    error :: T
end

# predefines various numerical types
const SFloat16 = SNum{Float16,Float32}
const SFloat32 = SNum{Float32,Float64}
const SFloat64 = SNum{Float64,DoubleFloats.Float128} # see also BigFloat

# copy constructor
SNum{T,PreciseT}(x::SNum) where {T,PreciseT} = SNum{T,PreciseT}(T(x.value), T(x.error))
SNum{T,PreciseT}(x::F) where {T,PreciseT} where F<:AbstractFloat = SNum{T,PreciseT}(T(x), zero(T))
SNum{T,PreciseT}(x::N) where {T,PreciseT} where N<:Integer = SNum{T,PreciseT}(T(x), T( PreciseT(x) - T(x) ))

#------------------------------------------------------------------------------
# methods

value(x::SNum) = x.value
error(x::SNum) = x.error

# tries to return a better approximation of the number by taking the numerical error into account
function corrected_value(x::SNum{<:AbstractFloat,PreciseT}) where PreciseT <: AbstractFloat
    PreciseT(x.value) + PreciseT(x.error)
end

# returns the number of (relative) significative digits of a couple (number,error)
# the exact 0 is handled by a special case (otherwise it cannot have any significativ digits)
function reliable_digits(value::T, error::T) where T
    if iszero(error)
        # no error -> theorically infinite precision
        typemax(T)
    elseif isnan(error)
        # if the error reached nan, we can trust no digit
        zero(T)
    elseif iszero(number)
        # we count the number of significant zeroes
        max(zero(T), -log10(abs(error)) - one(T))
    else
        relativeError = abs(error / value)
        if relativeError >= one(T)
            zero(T)
        else
            -log10(relativeError)
        end
    end
end

function reliable_digits(x::SNum{<:AbstractFloat,<:AbstractFloat})
    reliable_digits(x.value, x.error)
end

# string conversion operator
# displays only the significative digits
function Base.string(x::SNum{T,<:AbstractFloat}) where T <: AbstractFloat
    # since this is a maximum, we add two to avoid being too pessimistic (17 for double)
    nbDigitsMax = 17# numeric_limits<numberType>::digits10 + 2 # TODO
    fdigits = x |> reliable_digits |> floor

    if isnan(x.value) # not a number
        "nan"
    elseif isnan(x.error)
        "~nan~"
    elseif fdigits <= zero(T) # no significant digits
        # the first zeros might be significant
        digits = reliable_digits(zero(T), x.error) |> floor |> Integer
        if (abs(x.value) >= one(T)) || (digits <= zero(T)) # the number has no meaning
            "~numerical-noise~"
        else # some zeros are significant
            digits = min(nbDigitsMax, digits)
            format(zero(T), precision=digits-1, conversion="e")
        end
    else # a perfectly fine number
        digits = min(nbDigitsMax, fdigits) |> Integer
        format(x.value, precision=digits-1, conversion="e")
    end
end

# display function
Base.show(io::IO, x::SNum) = print(io, Base.string(x))

# internal representation
Base.repr(x::SNum) = string(typeof(x), "(val:", repr(x.value), " err:", repr(x.error),")")
Base.repr(x::SFloat16) = string("SFloat16(val:", repr(x.value), " err:", repr(x.error),")")
Base.repr(x::SFloat32) = string("SFloat32(val:", repr(x.value), " err:", repr(x.error),")")
Base.repr(x::SFloat64) = string("SFloat64(val:", repr(x.value), " err:", repr(x.error),")")

#------------------------------------------------------------------------------
# operators

function Base.:-(x::SNum)
    value = -x.value
    error = -x.error
    SNum(value, error)
end

function Base.:+(x::SNum, y::SNum)
    value, op_error = ErrorfreeArithmetic.two_sum(x.value, y.value)
    error = x.error + y.error + op_error
    SNum(value, error)
end

function Base.:-(x::SNum, y::SNum)
    value, op_error = ErrorfreeArithmetic.two_diff(x.value, y.value)
    error = x.error - y.error + op_error
    SNum(value, error)
end

function Base.:*(x::SNum, y::SNum)
    value, op_error = ErrorfreeArithmetic.two_prod(x.value, y.value)
    error = x.error*y.value + x.value*y.error + op_error
    SNum(value, error)
end

function Base.:/(x::SNum, y::SNum)
    value = x.value / y.value
    op_remainder = -fma(y.value, value, -x.value);
    error = ((op_remainder + x.error) - value*y.error) / (y.number + y.error)
    SNum(value, error)
end

# comparison opeators
for op = (:<, :<=)
    eval(quote
        Base.$op(x::SNum,y::SNum) = $op(x.value, y.value)
    end)
end

#------------------------------------------------------------------------------
# functions

# unary operations
for op = (:zero, :one, :nan, :typemin, :typemax)
    eval(quote
        Base.$op(x::SNum) = SNum($op(x.value))
    end)
end

function Base.:abs(x::SNum{T,<:AbstractFloat}) where T <: AbstractFloat
    if x.value >= zero(T)
        x
    else
        -x
    end
end

function Base.:sqrt(x::SNum{T,PreciseT}) where T<:AbstractFloat where PreciseT<:AbstractFloat
    value = sqrt(x.value)
    if iszero(value)
        error = x.error |> abs |> PreciseT |> sqrt |> T
        SNum(value, error)
    else
        op_remainder = -fma(value, value, -x.value)
        error = (op_remainder + x.error) / (value + value)
        SNum(value, error)
    end
end

#------------------------------------------------------------------------------
# Test

t = SFloat64(700)
repr(t)
show(t)
string(t)
