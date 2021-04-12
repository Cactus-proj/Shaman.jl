using Shaman
using Test

x = SFloat64(1.0)
y = SFloat64(2.0)
@test min(x, y) == x
@test max(x, y) == y
