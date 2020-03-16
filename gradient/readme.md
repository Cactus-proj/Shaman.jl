# Differentiation of Error-Free-Transforms

At the lowest level, `d(error) / d(op(x,y)) = 1` (continuous by pieces).
But at the same level, `d(flt(op(x,y))) / d(op(x,y)) = 0` as it is contant by pieces.

This might be too fine grained.

At a more coarse level, we have `d(flt(op(x,y))) / d(op(x,y)) = 1` as it is basically the identity.
And we can work under the hypothesis that `|error / op(x,y)| = cst` which implies `d(error) / d(op(x,y)) = error / op(x,y)`
(which can be made more fine grained for the addition as the error is separable in `error_x` and `error_y`)
