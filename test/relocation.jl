using Enzyme, Test
using LLVM
import GPUCompiler

# How a Julia object referenced by generated code reaches Enzyme differs between GPUCompiler
# majors: 1.x bakes the host address into the `julia.constgv` slot, 2.x keeps the slot symbolic
# until it is resolved. Enzyme must end up with the host address either way.
#
# These tests cover a toplevel job, whose references `emit_llvm` already resolves. The non-toplevel
# case, where Enzyme resolves a deferred job's references itself, is the "Nested Type Error"
# testset in test/basic.jl.

abstract type RelocAbs end
struct RelocConst{T} <: RelocAbs
    σ::T
end

const RELOC_KEEP = Any[]

function reloc_stores_constant(x)
    dists = RelocAbs[RelocConst{Float64}(1.0)]
    push!(RELOC_KEEP, dists)
    return @inbounds dists[1].σ
end

# A constant that differentiated host code stores into GC-tracked memory must be the real heap
# object (a module-resident replica would make the collector fault on its mark bits).
@testset "constant global survives GC" begin
    empty!(RELOC_KEEP)
    res = autodiff(ForwardWithPrimal, Const(reloc_stores_constant), Duplicated{Float64}, Duplicated(2.7, 3.1))
    @test res[1] == 0.0
    @test res[2] == 1.0

    stored = RELOC_KEEP[1][1]
    @test stored === RelocConst{Float64}(1.0)
    GC.gc(true)
    @test RELOC_KEEP[1][1] === RelocConst{Float64}(1.0)
    empty!(RELOC_KEEP)
end

# The module GPUCompiler 2.x hands Enzyme for a job compiled on behalf of another keeps its slots
# symbolic until the requesting job lowers them, so they are declarations when Enzyme validates
# the module. Folding a load of one takes the object from the recorded values, and inserts a
# global named after it: no address goes into the module.
@static if Enzyme.Compiler.HAS_GPUCOMPILER_2
    @testset "constant-load folding of a symbolic slot" begin
        world = Base.get_world_counter()
        mi = Enzyme.Compiler.my_methodinstance(Forward, typeof(reloc_stores_constant), Tuple{Float64}, world)
        config = GPUCompiler.CompilerConfig(
            Enzyme.Compiler.DefaultCompilerTarget(),
            Enzyme.Compiler.PrimalCompilerParams(Enzyme.API.DEM_ForwardMode);
            kernel = false, libraries = true, toplevel = false, optimize = false,
            cleanup = false, only_entry = false, validate = false, entry_abi = :specfunc,
        )
        job = GPUCompiler.CompilerJob(mi, config, world)
        GPUCompiler.JuliaContext() do _
            GPUCompiler.prepare_job!(job)
            mod, meta = GPUCompiler.emit_llvm(job)
            slots = Set(rec.name for rec in meta.relocations.records)
            enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
            Enzyme.Compiler.record_julia_values!(enzyme_ctx, job, meta)
            nchecked = 0
            for f in mod.functions, bb in f.blocks, inst in bb.instructions
                isa(inst, LLVM.LoadInst) || continue
                gv = inst.operands[1]
                isa(gv, LLVM.GlobalVariable) && gv.name in slots || continue
                gv.initializer === nothing || continue
                for u in inst.uses
                    user = u.user
                    isa(user, LLVM.Instruction) || continue
                    T = user.value_type
                    isa(T, LLVM.PointerType) && T.addrspace == Enzyme.Compiler.Tracked || continue
                    folded = Enzyme.Compiler.try_replace_constant_load!(user, enzyme_ctx; do_replace = false)
                    folded === user && continue # e.g. a mutable object, which is not folded
                    @test startswith(folded.name, "ejl_inserted")
                    legal, val = Enzyme.Compiler.absint(folded, enzyme_ctx)
                    @test legal
                    addr = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), val))
                    @test !occursin(string(addr), folded.name)
                    nchecked += 1
                end
            end
            # Only Julia 1.11+ emits the slots as declarations.
            GPUCompiler.supports_relocatable_ir() && @test nchecked > 0
        end
    end
end

# The device module of a derivative refers to Julia values through `ejl_` globals, which only the
# host JIT resolves. GPUCompiler 2.x is handed a slot and a relocation record for each instead.
# (GPUCompiler 1.x, which resolves nothing, gets the address; see test/absint.jl.)
@testset "Julia-value globals in a device module" begin
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
        T_int8 = LLVM.Int8Type()
        mod = LLVM.Module("device")
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        key = Enzyme.insert_julia_value!(enzyme_ctx, RelocConst{Float64})
        gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * key, Enzyme.Compiler.Tracked)

        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.Int1Type(), [T_prjlvalue, LLVM.Int1Type()]))
        LLVM.IRBuilder() do B
            entry, other, join = (LLVM.BasicBlock(fn, n) for n in ("entry", "other", "join"))
            LLVM.position!(B, LLVM.at_end(entry))
            LLVM.br!(B, fn.parameters[2], join, other)
            LLVM.position!(B, LLVM.at_end(other))
            LLVM.br!(B, join)
            LLVM.position!(B, LLVM.at_end(join))
            # Used directly, through a phi, and through constant expressions.
            phi = LLVM.phi!(B, T_prjlvalue)
            append!(phi.incoming, [(gv, entry), (fn.parameters[1], other)])
            # Typed pointers (Julia 1.10, or a context without opaque pointers) want the casts.
            bytes = LLVM.const_bitcast(gv, LLVM.PointerType(T_int8, Enzyme.Compiler.Tracked))
            field = LLVM.const_inbounds_gep(T_int8, bytes, [LLVM.ConstantInt(Int64(8))])
            field = LLVM.bitcast!(B, field, LLVM.PointerType(T_prjlvalue, Enzyme.Compiler.Tracked))
            loaded = LLVM.load!(B, T_prjlvalue, LLVM.addrspacecast!(B, field, LLVM.PointerType(T_prjlvalue, Enzyme.Compiler.Derived)))
            same = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, phi, loaded)
            LLVM.ret!(B, LLVM.and!(B, same, LLVM.icmp!(B, LLVM.API.LLVMIntEQ, fn.parameters[1], gv)))
        end
        @test LLVM.verify(mod) === nothing

        @static if Enzyme.Compiler.HAS_GPUCOMPILER_2
            relocs = GPUCompiler.Relocations()
            Enzyme.Compiler.relocate_julia_value_globals!(mod, relocs, enzyme_ctx.inserted_values, "job")
            @test LLVM.verify(mod) === nothing
            @test !haskey(mod.globals, "ejl_" * key)
            slot_name = "ejl_slot_" * GPUCompiler.safe_name(key) * "_job"
            @test haskey(mod.globals, slot_name)
            @test (mod.globals[slot_name]).initializer === nothing
            rec = only(relocs.records)
            @test rec.name == slot_name
            @test rec.target isa GPUCompiler.JuliaValueRef
            @test rec.target.value === RelocConst{Float64}
            # No address of the value is left in the module.
            addr = string(UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), RelocConst{Float64})))
            @test !occursin(addr, string(mod))
        end
        LLVM.dispose(mod)
    end
end

# Each compilation counts its inserted values from one, so two derivatives can use one key for
# two different values. A kernel links the device modules of all the derivatives that it
# requested. The namespace of the job in the name of the slot keeps the slots apart.
function reloc_device_module(name::String, @nospecialize(val), namespace::String)
    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
    key = Enzyme.insert_julia_value!(enzyme_ctx, val)
    mod = LLVM.Module(name)
    gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * key, Enzyme.Compiler.Tracked)
    fn = LLVM.Function(mod, name, LLVM.FunctionType(LLVM.Int1Type(), [T_prjlvalue]))
    LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        LLVM.ret!(B, LLVM.icmp!(B, LLVM.API.LLVMIntEQ, fn.parameters[1], gv))
    end
    relocs = GPUCompiler.Relocations()
    Enzyme.Compiler.relocate_julia_value_globals!(mod, relocs, enzyme_ctx.inserted_values, namespace)
    return key, mod, relocs
end

@static if Enzyme.Compiler.HAS_GPUCOMPILER_2
    @testset "Julia-value slots of two derivatives in one kernel" begin
        LLVM.Context() do ctx
            key1, mod1, relocs1 = reloc_device_module("f1", RelocConst{Float64}, "job1")
            key2, mod2, relocs2 = reloc_device_module("f2", RelocConst{Float32}, "job2")
            @test key1 == key2
            kernel = LLVM.Module("kernel")
            kernel_relocs = GPUCompiler.Relocations()
            GPUCompiler.link_relocatable!(kernel, kernel_relocs, mod1, relocs1)
            GPUCompiler.link_relocatable!(kernel, kernel_relocs, mod2, relocs2)
            @test LLVM.verify(kernel) === nothing
            targets = Dict(rec.name => rec.target.value for rec in kernel_relocs.records)
            slot1 = "ejl_slot_" * GPUCompiler.safe_name(key1) * "_job1"
            slot2 = "ejl_slot_" * GPUCompiler.safe_name(key2) * "_job2"
            @test targets == Dict(slot1 => RelocConst{Float64}, slot2 => RelocConst{Float32})
            @test haskey(kernel.globals, slot1)
            @test haskey(kernel.globals, slot2)
            LLVM.dispose(kernel)
        end
    end
end

# In device code GPUCompiler 2.x gives an `isbits` value a box in the module instead of the
# address of a host one, `{header, bytes}`, and points the slot at the bytes: no relocation record
# names the value. Analysis reads it out of the box; the type is the header's small type tag, or,
# for a type without one, the target of the header's relocation record.
@testset "absint reads a materialized box" begin
    LLVM.Context() do ctx
        W = sizeof(Int)
        T_word = LLVM.IntType(8W)
        T_i8 = LLVM.Int8Type()
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_pjlvalue = LLVM.PointerType(T_jlvalue)
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
        mod = LLVM.Module("device")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
        B = LLVM.IRBuilder()
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        function boxed_slot(name, hdr::UInt, val)
            bytes = collect(reinterpret(UInt8, [val]))
            init = LLVM.ConstantStruct([LLVM.ConstantInt(T_word, hdr), LLVM.ConstantDataArray(T_i8, bytes)])
            box = LLVM.GlobalVariable(mod, init.value_type, name * "_box")
            box.initializer = init
            box.constant = true
            payload = LLVM.const_gep(init.value_type, box, LLVM.Constant[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(1))])
            slot = LLVM.GlobalVariable(mod, T_pjlvalue, name)
            slot.initializer = LLVM.const_pointercast(payload, T_pjlvalue)
            slot.constant = true
            slot.metadata["julia.constgv"] = LLVM.MDNode(LLVM.Metadata[])
            load = LLVM.addrspacecast!(B, LLVM.load!(B, T_pjlvalue, slot), T_prjlvalue)
            return slot, load
        end
        # The header of a boxed `Int64`: its small type tag.
        boxed = Ref{Any}(Int64(7))
        tag = GC.@preserve boxed unsafe_load(Ptr{UInt}(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), boxed[]) - W)) & ~UInt(15)
        int_slot, int_load = boxed_slot("int_slot", tag, Int64(7))
        float_slot, float_load = boxed_slot("float_slot", UInt(0), 2.5)
        LLVM.ret!(B)
        LLVM.dispose(B)

        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        @test Enzyme.Compiler.julia_value_of_slot(int_slot, enzyme_ctx) == Some{Any}(Int64(7))
        @test Enzyme.Compiler.absint(int_load, enzyme_ctx) == (true, Int64(7))
        # No host address stands for the value: the load is not folded.
        @test Enzyme.Compiler.try_replace_constant_load!(int_load, enzyme_ctx; do_replace = false) === int_load
        # A type without a small tag needs the header's relocation record.
        @test Enzyme.Compiler.julia_value_of_slot(float_slot, enzyme_ctx) === nothing
        @static if Enzyme.Compiler.HAS_GPUCOMPILER_2
            relocs = GPUCompiler.Relocations()
            GPUCompiler.add_relocation!(relocs, GPUCompiler.InteriorSite, "float_slot_box", 0, GPUCompiler.JuliaValueRef(Float64))
            push!(enzyme_ctx.relocations, relocs)
            @test Enzyme.Compiler.julia_value_of_slot(float_slot, enzyme_ctx) == Some{Any}(2.5)
            @test Enzyme.Compiler.absint(float_load, enzyme_ctx) == (true, 2.5)
        end
        LLVM.dispose(mod)
    end
end

# Verify `InlineABI` AOT value relocation (`InlineThunk`) across separate processes in a
# precompiled package image. Requires Julia 1.11+ (`GPUCompiler.supports_relocatable_ir()`),
# as Julia 1.10's codegen bakes raw `inttoptr` addresses directly into IR before Enzyme sees it.
@testset "InlineABI AOT value relocation in a package image" begin
    if !(Enzyme.Compiler.HAS_GPUCOMPILER_2 && GPUCompiler.supports_relocatable_ir())
        @info "InlineABI AOT relocation test skipped (Julia does not emit relocatable IR)" VERSION
    else
        pkg_src = """
        module EnzymeInlineABIAOT
        using Enzyme, LinearAlgebra

        const SCALE = Ref(2.5)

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

        harmonic(x) = sin(x) / x
        @noinline _inner_scale(x) = SCALE[] * x
        @noinline _outer_scale(x) = _inner_scale(x) * x

        function grad_alloc!(g::Vector{Float64}, x::Vector{Float64})
            fill!(g, 0.0)
            Enzyme.autodiff(set_abi(Reverse, InlineABI), alloc_fn, Active, Duplicated(x, g))
            return g
        end

        d_harmonic(x::Float64) = Enzyme.autodiff(set_abi(Forward, InlineABI), harmonic, Duplicated(x, 1.0))[1]
        d_scaled(x::Float64) = Enzyme.autodiff(set_abi(Reverse, InlineABI), _outer_scale, Active(x))[1][1]

        # A `ccall` into a library (BLAS), whose address differs in each process.
        blas_fn(x::Vector{Float64}) = dot(x, x)
        function grad_blas!(g::Vector{Float64}, x::Vector{Float64})
            fill!(g, 0.0)
            Enzyme.autodiff(set_abi(Reverse, InlineABI), blas_fn, Active, Duplicated(x, g))
            return g
        end

        # A call Julia cannot resolve statically: the rule for it passes Julia values (the
        # runtime function, `Val`s, type tags) that have no name in the module.
        const TABLE = Any[2.0, 3.0f0]
        @noinline unstable(x, i) = x * TABLE[i]
        unstable_sum(x) = (unstable(x, 1)::Float64) + (unstable(x, 2)::Float64)
        d_unstable(x::Float64) = Enzyme.autodiff(set_abi(Reverse, InlineABI), unstable_sum, Active(x))[1][1]

        # Force compilation during precompilation so the package image carries the `InlineThunk`.
        const AT_BUILD = (
            grad_alloc!(zeros(2), [1.0, 2.0]), d_harmonic(3.0), d_scaled(2.0),
            grad_blas!(zeros(2), [1.0, 2.0]), d_unstable(1.0),
        )
        end
        """
        build_relevant(arg::AbstractString) = !(
            startswith(arg, "--check-bounds") || startswith(arg, "--code-coverage") ||
                startswith(arg, "--track-allocation") || startswith(arg, "--inline") ||
                startswith(arg, "--pkgimages") || startswith(arg, "--depwarn")
        )
        exec = String[arg for arg in Base.julia_cmd().exec if build_relevant(arg)]
        push!(exec, "--pkgimages=yes")
        mktempdir() do load_path
            write(joinpath(load_path, "EnzymeInlineABIAOT.jl"), pkg_src)
            code = """
            using Enzyme, EnzymeInlineABIAOT
            g = EnzymeInlineABIAOT.grad_alloc!(zeros(3), [1.0, 2.0, 3.0])
            dh = EnzymeInlineABIAOT.d_harmonic(3.0)
            ds = EnzymeInlineABIAOT.d_scaled(4.0)
            caught = try
                EnzymeInlineABIAOT.d_harmonic(Inf)
                false
            catch e
                e isa DomainError
            end
            gb = EnzymeInlineABIAOT.grad_blas!(zeros(3), [1.0, 2.0, 3.0])
            du = EnzymeInlineABIAOT.d_unstable(2.0)
            print(g[1], " ", g[2], " ", g[3], " ", dh, " ", ds, " ", caught, " ", gb[1], " ", gb[2], " ", gb[3], " ", du)
            """
            # First process builds the package image; second loads and runs it in a fresh process.
            expected_alloc = [2 * x * sin(x) * (sin(x) + x * cos(x)) for x in (1.0, 2.0, 3.0)]
            expected_dh = (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2
            for _ in 1:2
                out = IOBuffer()
                err = IOBuffer()
                cmd = addenv(
                    `$(Cmd(exec)) --project=$(Base.active_project()) --startup-file=no -e $code`,
                    "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"),
                )
                ok = success(pipeline(cmd; stdout = out, stderr = err))
                ok || println(stderr, "InlineABI pkgimage child failed:\n", String(take!(err)))
                @test ok
                if ok
                    fields = split(String(take!(out)))
                    @test length(fields) == 10
                    if length(fields) == 10
                        @test parse.(Float64, fields[1:3]) ≈ expected_alloc
                        @test parse(Float64, fields[4]) ≈ expected_dh
                        @test parse(Float64, fields[5]) ≈ 20.0
                        @test fields[6] == "true"
                        @test parse.(Float64, fields[7:9]) ≈ [2.0, 4.0, 6.0]
                        @test parse(Float64, fields[10]) ≈ 5.0
                    end
                end
            end
        end
    end
end
