using Test

# the fields of two runs must have identical bits
function test_same_fields(a, b)
    for name in (:Vx, :Vy, :P, :theta)
        @test getfield(a, name) == getfield(b, name)
    end
    return
end
