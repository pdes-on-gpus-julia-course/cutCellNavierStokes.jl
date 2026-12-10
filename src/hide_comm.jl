# Hidden halo exchange of the pressure on the GPU, shared by the 2D and 3D solvers
# (steps_2d.jl, steps_3d.jl): the boundary strips of the local block are updated first, then
# the exchange overlaps the update of the inner cells, as in ParallelStencil's
# @hide_communication, with the streams ordered by CUDA events instead of a wait of the host.

@static if BACKEND == "CUDA"
    # reusable events, created on first use (needs a CUDA context)
    const EVENTS = CuEvent[]
    const QUEUED, INNER_DONE, HALO_DONE = 1, 2, 3

    function stream_event(i)
        while length(EVENTS) < i
            push!(EVENTS, CuEvent(CUDA.EVENT_DISABLE_TIMING))
        end
        return EVENTS[i]
    end

    # Hidden update without blocking the host before it: the side streams wait for the task
    # stream on the GPU (event), not via @synchronize. `launch(range, stream)` starts the
    # kernel that writes the inner values of the pressure on a range; `arrays` are all its
    # arrays. `strips` and `inner` are the ranges of the local block (pressure_ranges_2d,
    # pressure_ranges_3d). `exchange()` exchanges the halo of the pressure; `direct_halo`: it
    # is the direct exchange (halo_2d.jl, halo_3d.jl), not update_halo!.
    function hidden_update!(launch, exchange, arrays, strips, inner, direct_halo)
        task = CUDA.stream()
        s_inner = ParallelStencil.ParallelKernel.get_custream(1)

        # CUDA.jl would order every use of an array on another stream (also the exchange)
        # after its last use, i.e. after the inner cells: off here, the order is explicit below
        foreach(A -> CUDA.enable_synchronization!(A, false), arrays)

        # side streams start after the queued kernels (they write DP or P)
        queued = stream_event(QUEUED)
        CUDA.record(queued, task)

        # boundary strips first, on high priority streams
        for (i, r) in enumerate(strips)
            s = ParallelStencil.ParallelKernel.get_priority_custream(i)
            CUDA.wait(queued, s)
            launch(r, s)
        end

        # inner cells overlap the exchange
        CUDA.wait(queued, s_inner)
        launch(inner, s_inner)

        # wait for the strips (blocking wait as in @synchronize: CUDA.jl's default polling
        # wait was slower)
        for i in eachindex(strips)
            @synchronize(ParallelStencil.ParallelKernel.get_priority_custream(i))
        end

        if !direct_halo
            # update_halo! runs on its own high priority streams
            exchange()
        else
            # direct exchange on a high priority stream (idle now): on the task stream, its
            # pack and unpack kernels would wait behind the blocks of the inner kernel
            s_halo = ParallelStencil.ParallelKernel.get_priority_custream(1)
            CUDA.stream!(s_halo) do
                exchange()
            end

            # later kernels on the task stream wait for the unpack
            halo_done = stream_event(HALO_DONE)
            CUDA.record(halo_done, s_halo)
            CUDA.wait(halo_done, task)
        end

        # later kernels on the task stream wait for the inner cells (GPU side again)
        inner_done = stream_event(INNER_DONE)
        CUDA.record(inner_done, s_inner)
        CUDA.wait(inner_done, task)

        foreach(A -> CUDA.enable_synchronization!(A, true), arrays)

        return
    end
end
