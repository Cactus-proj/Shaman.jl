#using Pkg
#Pkg.add("ErrorfreeArithmetic")
#Pkg.add("DoubleFloats")
#Pkg.add("Format")
using ErrorfreeArithmetic
using DoubleFloats
using Format

# references to define my own numeric type:
# https://github.com/ffevotte/StochasticArithmetic.jl/blob/master/src/sfloat.jl
# https://github.com/JeffreySarnoff/SingleFloats.jl/blob/master/src/math/Single32.jl
# https://github.com/JeffreySarnoff/SingleFloats.jl/blob/master/src/type/Single32.jl

#------------------------------------------------------------------------------
# Type definition

# encapsulate a number and its numerical error
struct SNum{T,PreciseT} <: AbstractFloat
    value :: T
    error :: T
end

# constructor
SNum{T,PreciseT}(x::SNum) where {T,PreciseT} = SNum{T,PreciseT}(T(x.value), T(x.error))
SNum{T,PreciseT}(x::T) where {T,PreciseT} = SNum{T,PreciseT}(x, zero(T))
SNum{T,PreciseT}(x::F) where {T,PreciseT} where F<:Number = SNum{T,PreciseT}(T(x), T( PreciseT(x) - T(x) ))

# cast
N(x::SNum{T,PreciseT}) where {T,PreciseT} where N = N(x.value)

# predefines various numerical types
const SFloat16 = SNum{Float16,Float32}
shaman_type(::Type{Float16}) = SFloat16
const SFloat32 = SNum{Float32,Float64}
shaman_type(::Type{Float32}) = SFloat32
const SFloat64 = SNum{Float64,DoubleFloats.Float128} # see also BigFloat
shaman_type(::Type{Float64}) = SFloat64

# promotion rule for mixed precision operations
base_type(::Type{T}) where {T<:Number} = T
base_type(::Type{SNum{T,PreciseT}}) where {T,PreciseT} = T
shaman_type(::T) where T = throw("Please define shaman_type for your type T as SNum(T,PreciseT) where PreciseT has more precision than T")
Base.promote_rule(::Type{T1}, ::Type{T2}) where {T1<:SNum, T2} = shaman_type(promote_type(base_type(T1), base_type(T2)))

#------------------------------------------------------------------------------
# methods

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
    elseif iszero(value)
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
# displays only the significant digits
function Base.string(x::SNum{T,<:AbstractFloat}) where T <: AbstractFloat
    nbDigitsMax = 17 # maximum number of digits displayed
    fdigits = x |> reliable_digits |> floor
    if isnan(x.value) # not a number
        "Nan"
    elseif isnan(x.error)
        "~Nan~"
    elseif fdigits <= zero(T) # no significant digits
        # the first zeros might be significant
        digits = reliable_digits(zero(T), x.error) |> floor |> Integer
        if (abs(x.value) >= one(T)) || (digits <= zero(T)) # the number has no meaning
            "~numerical-noise~"
        else # some zeros are significant
            digits = min(nbDigitsMax, digits)
            format(zero(T), precision=digits, conversion="e")
        end
    else # a perfectly fine number
        digits = min(nbDigitsMax, fdigits) |> Integer
        format(x.value, precision=digits, conversion="e")
    end
end

# display function
Base.show(io::IO, x::SNum) = print(io, Base.string(x))

#------------------------------------------------------------------------------
# operators

function Base.:-(x::SNum{T,PreciseT}) where {T,PreciseT}
    value = -x.value
    error = -x.error
    SNum{T,PreciseT}(value, error)
end

function Base.:+(x::SNum{T,PreciseT}, y::SNum{T,PreciseT}) where {T,PreciseT}
    value, op_error = ErrorfreeArithmetic.two_sum(x.value, y.value)
    error = x.error + y.error + op_error
    SNum{T,PreciseT}(value, error)
end

function Base.:-(x::SNum{T,PreciseT}, y::SNum{T,PreciseT}) where {T,PreciseT}
    value, op_error = ErrorfreeArithmetic.two_diff(x.value, y.value)
    error = x.error - y.error + op_error
    SNum{T,PreciseT}(value, error)
end

function Base.:*(x::SNum{T,PreciseT}, y::SNum{T,PreciseT}) where {T,PreciseT}
    value, op_error = ErrorfreeArithmetic.two_prod(x.value, y.value)
    error = x.error*y.value + x.value*y.error + op_error
    SNum{T,PreciseT}(value, error)
end

function Base.:/(x::SNum{T,PreciseT}, y::SNum{T,PreciseT}) where {T,PreciseT}
    value = x.value / y.value
    op_remainder = -fma(y.value, value, -x.value)
    error = ((op_remainder + x.error) - value*y.error) / (y.value + y.error)
    SNum{T,PreciseT}(value, error)
end

# binary comparison operators
for op = (:cmp, :(==), :(!=), :(>=), :(<=), :(>), :(<), :isless, :isequal)
    eval(quote
        Base.$op(x::SNum,y::SNum) = $op(x.value, y.value)
        Base.$op(x::SNum,y::F) where F<:Number = $op(x.value, y)
        Base.$op(x::F,y::SNum) where F<:Number = $op(x, y.value)
    end)
end

# unary comparison operators
for op = (:iszero, :isone, :isnan, :isinf, :isinteger)
    eval(quote
        Base.$op(x::SNum) = $op(x.value)
    end)
end

#------------------------------------------------------------------------------
# functions

# type methods
for op = (:zero, :one, :typemin, :typemax, :floatmin, :floatmax, :eps, :precision)
    eval(quote
        Base.$op(::SNum{T,PreciseT}) where {T,PreciseT} = SNum{T,PreciseT}($op(T))
    end)
end

# simple unary functions
for op = (:exp, :cos, :sin, :tan, :atan, :cosh, :sinh, :atanh, :asinh, :exp2, :expm1, :cbrt, :ceil, :floor, :trunc, :round)
    eval(quote
        function Base.$op(x::SNum{T,PreciseT}) where T<:AbstractFloat where PreciseT<:AbstractFloat
            value = $op(x.value)
            value_corr = x |> corrected_value |> $op
            error = T(value_corr - value)
            SNum{T,PreciseT}(value, error)
        end
    end)
end

# various logarithms
for op = (:log, :log10, :log2)
    eval(quote
        function Base.$op(x::SNum{T,PreciseT}) where T<:AbstractFloat where PreciseT<:AbstractFloat
            value = $op(x.value)
            value_corr = corrected_value(x)
            if (value_corr <= zero(PreciseT)) && (x.value <= zero(T))
                # value is, and should be, -inf or nan
                error = zero(T)
                SNum{T,PreciseT}(value, error)
            elseif value_corr < zero(PreciseT)
                # only the value corrected is below zero
                error = typemin(T) #-infinity
                SNum{T,PreciseT}(value, error)
            else
                # all is well
                error::T = $op(value_corr) - value
                SNum{T,PreciseT}(value, error)
            end
        end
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
        SNum{T,PreciseT}(value, error)
    else
        op_remainder = -fma(value, value, -x.value)
        error = (op_remainder + x.error) / (value + value)
        SNum{T,PreciseT}(value, error)
    end
end
