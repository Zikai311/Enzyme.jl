using Enzyme, Test

# Enzyme in a program compiled by `juliac --trim`.
# A trimmed program runs without Julia's compiler, so Enzyme generates every derivative while
# `juliac` builds the program and links it into the caller (`InlineABI`, which stands in for
# `FFIABI` during system-image generation, relocating referenced Julia values through
# `Base.llvmcall` arguments). The trim verifier keeps every `__init__`, so Enzyme's compiler
# modules initialize lazily on first use instead.

# Options the test process may run under that disable package images or add instrumentation.
function build_relevant(arg::AbstractString)
    return !(
        startswith(arg, "--check-bounds") || startswith(arg, "--code-coverage") ||
            startswith(arg, "--track-allocation") || startswith(arg, "--inline") ||
            startswith(arg, "--pkgimages") || startswith(arg, "--depwarn")
    )
end

driver_julia_cmd() = Cmd(String[arg for arg in Base.julia_cmd().exec if build_relevant(arg)])

const JULIAC = joinpath(Sys.BINDIR, Base.DATAROOTDIR, "julia", "juliac", "juliac.jl")

# `juliac` compiles with the default compiler of the system; `JULIA_CC` overrides it.
function c_compiler()
    haskey(ENV, "JULIA_CC") && return ENV["JULIA_CC"]
    for c in ("gcc", "clang", "cc")
        Sys.which(c) === nothing || return c
    end
    return nothing
end

# `juliac` links the image against libjulia alone. A derivative calls into the C math
# library (the derivative of `sin` calls `cos`), which the linker of Linux wants named on the
# command line, before the image at that, so keep it needed.
function build_env()
    cc = c_compiler()
    Sys.islinux() || return ()
    return ("JULIA_CC" => "$cc -Wl,--no-as-needed -lm",)
end

# `juliac.jl` ships in Julia 1.12; Windows builds want a compiler artifact this test does not
# provide for.
const CAN_RUN = VERSION >= v"1.12" && isfile(JULIAC) && !Sys.iswindows() && c_compiler() !== nothing

const APP = """
using Enzyme, LinearAlgebra

# Not yet `--trim`-clean upstream: the `__init__` of Pkg's REPL extension (loaded because
# LazyArtifacts depends on Pkg and GPUCompiler on REPL), and that of GPUCompiler, which asks
# `stderr` whether it has color. Both are replaced the way `juliac-trim-stdlib.jl` replaces
# the `__init__` of Pkg itself.
let
    Pkg = Base.maybe_root_module(Base.PkgId(Base.UUID("44cfe95a-1eb2-52ea-b672-e2afdf69b78f"), "Pkg"))
    if Pkg !== nothing
        REPLExt = Base.get_extension(Pkg, :REPLExt)
        REPLExt === nothing || @eval REPLExt __init__() = Base.time_ns()
    end
    GPUCompiler = Base.maybe_root_module(Base.PkgId(Base.UUID("61eb1bfa-7361-4325-ad38-22787b887f55"), "GPUCompiler"))
    GPUCompiler === nothing || @eval GPUCompiler __init__() = Base.time_ns()
end

cubic(x) = x * x * x
harmonic(x) = sin(x) / x

# Reverse mode over an array, through a `Duplicated` shadow.
function grad_sum_cubic!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, x -> sum(cubic, x), Duplicated(x, g))
    return nothing
end

# Reverse mode with heap allocation and reverse tape (exercises AOT Julia-value relocation).
function alloc_fn(x::Vector{Float64})
    y = similar(x)
    @inbounds for i in eachindex(x)
        y[i] = sin(x[i]) * x[i]
    end
    s = 0.0
    @inbounds for i in eachindex(y)
        s += y[i] * y[i]
    end
    return s
end

function grad_alloc!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, alloc_fn, Active, Duplicated(x, g))
    return nothing
end

# Reverse mode through a `ccall` into a library (BLAS), resolved where the program runs.
blas_fn(x::Vector{Float64}) = dot(x, x)
function grad_blas!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, blas_fn, Active, Duplicated(x, g))
    return nothing
end

# Reverse mode of a scalar, returned as a value.
d_cubic(x::Float64) = Enzyme.autodiff(Reverse, cubic, Active(x))[1][1]

# Split reverse mode (`autodiff_thunk`).
function split_cubic(x::Float64)
    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(cubic)}, Active, Active{Float64})
    tape, primal = fwd(Const(cubic), Active(x))
    return primal, rev(Const(cubic), Active(x), 1.0, tape)[1][1]
end

# Forward mode (and batched forward mode).
d_harmonic(x::Float64) = Enzyme.autodiff(Forward, harmonic, Duplicated(x, 1.0))[1]
d_harmonic_batch(x::Float64) = Enzyme.autodiff(Forward, harmonic, BatchDuplicated(x, (1.0, 2.0)))[1]

Base.@ccallable function main()::Cint
    x = [1.0, 2.0, 3.0]
    g = zeros(3)
    grad_sum_cubic!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    grad_alloc!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    grad_blas!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    print(Core.stdout, d_cubic(2.0), " ")
    p, d = split_cubic(2.0)
    print(Core.stdout, p, " ", d, " ")
    print(Core.stdout, d_harmonic(3.0), " ")
    b = d_harmonic_batch(3.0)
    print(Core.stdout, b[1], " ", b[2], " ")
    caught = try
        d_harmonic(Inf)
        0.0
    catch e
        e isa DomainError ? 1.0 : 0.0
    end
    println(Core.stdout, caught)
    return 0
end
"""

const EXPECTED = Float64[
    3 * 1.0^2, 3 * 2.0^2, 3 * 3.0^2,
    (2 * x * sin(x) * (sin(x) + x * cos(x)) for x in (1.0, 2.0, 3.0))...,
    2 * 1.0, 2 * 2.0, 2 * 3.0,
    3 * 2.0^2,
    2.0^3, 3 * 2.0^2,
    (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2,
    (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2, 2 * (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2,
    1.0,
]

@testset "a program compiled by juliac --trim" begin
    if !CAN_RUN
        @info "juliac test skipped" VERSION isfile(JULIAC) Sys.iswindows() c_compiler()
    else
        mktempdir() do dir
            app = joinpath(dir, "app.jl")
            write(app, APP)
            exe = joinpath(dir, "app")
            build = addenv(
                `$(driver_julia_cmd()) --project=$(Base.active_project()) --startup-file=no $JULIAC --output-exe $exe --experimental --trim=safe --compile-ccallable $app`,
                "JULIA_LOAD_PATH" => join([Base.active_project(), "@stdlib"], Sys.iswindows() ? ";" : ":"),
                build_env()...,
            )
            err = IOBuffer()
            built = success(pipeline(build; stdout = devnull, stderr = err))
            built || println(stderr, "juliac failed:\n", String(take!(err)))
            @test built
            if built
                out = IOBuffer()
                ran = success(pipeline(`$exe`; stdout = out, stderr = err))
                ran || println(stderr, "the trimmed program failed:\n", String(take!(err)))
                @test ran
                if ran
                    values = parse.(Float64, split(String(take!(out))))
                    @test length(values) == length(EXPECTED)
                    if length(values) == length(EXPECTED)
                        @test values ≈ EXPECTED
                    end
                end
            end
        end
    end
end
