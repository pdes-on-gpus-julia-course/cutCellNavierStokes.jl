# Output of the 3D solver: VTK files for ParaView, written by WriteVTK.
#
# Every frame is a parallel rectilinear grid (`.pvtr`): each process writes its own block
# (`.vtr`) of cell data on its local vertices xv, yv, zv, nothing is gathered. The blocks of
# neighbouring processes share the vertex plane between them, as the `extents` of a parallel
# VTK file require. A ParaView collection (`.pvd`, written by process 0) lists the frames with
# their simulated times. Cell data, in single precision:
# - `P`: pressure;
# - `V`: velocity interpolated to the cell centres (3-vector; ParaView shows its magnitude
#   and computes the vorticity with the Gradient filter);
# - `phi`: the body potential at the cell centres, constant in time; the body is its contour
#   at 0 (Contour filter), the solid where `phi <= 0`.
#
# Layout of the output directory `outdir`:
#   navier_stokes_3d.pvd              collection, open this in ParaView
#   navier_stokes_3d_0001.pvtr        frame 1, refers to its blocks
#   navier_stokes_3d_0001/            blocks of frame 1, one .vtr per process
#   ...

import WriteVTK

# velocity interpolated to the cell centres, average of the two faces of the cell
@parallel_indices (ix, iy, iz) function cell_velocity_3d!(Vcx, Vcy, Vcz, Vx, Vy, Vz)
    @inbounds begin
        Vcx[ix, iy, iz] = 0.5 * (Vx[ix+1, iy+1, iz+1] + Vx[ix+2, iy+1, iz+1])
        Vcy[ix, iy, iz] = 0.5 * (Vy[ix+1, iy+1, iz+1] + Vy[ix+1, iy+2, iz+1])
        Vcz[ix, iy, iz] = 0.5 * (Vz[ix+1, iy+1, iz+1] + Vz[ix+1, iy+1, iz+2])
    end
    return
end

# state of the VTK output: directory and base name of the files, device buffers of the
# cell-centred velocity, the potential at the local cell centres, the extents (vertex index
# ranges in the global grid) of the blocks of all processes, and the number of frames written
mutable struct VTKOutput3D{A<:AbstractArray{Float64,3}}
    const outdir::String
    const name::String
    const Vcx::A
    const Vcy::A
    const Vcz::A
    const phi::Array{Float32,3}
    const extents::Vector{NTuple{3,UnitRange{Int}}}
    nframes::Int
end

# set up the output into `outdir` (created by process 0); called by all processes
function init_vis_3d(grid, potential, outdir; name = "navier_stokes_3d")
    (; nx, ny, nz, xc, yc, zc, dims, me, comm) = grid

    me == 0 && mkpath(outdir)
    phi = Float32[potential(x, y, z) for x in xc, y in yc, z in zc]

    # blocks of the processes in the order of their ranks (part = rank + 1); equal block
    # sizes, so that every process knows all extents without communication
    extents = map(0:(prod(dims)-1)) do r
        cx, cy, cz = MPI.Cart_coords(comm, r)
        (cx * nx .+ (1:(nx+1)), cy * ny .+ (1:(ny+1)), cz * nz .+ (1:(nz+1)))
    end

    return VTKOutput3D(
        String(outdir),
        String(name),
        @zeros(nx, ny, nz),
        @zeros(nx, ny, nz),
        @zeros(nx, ny, nz),
        phi,
        extents,
        0,
    )
end

# write the current fields as the next frame, at time t, and add it to the collection;
# called by all processes
function record_frame!(out::VTKOutput3D, F::Fields3D, grid, t)
    (; nx, ny, nz, xv, yv, zv, me, comm) = grid
    (; Vcx, Vcy, Vcz) = out

    @launch (1:nx, 1:ny, 1:nz) cell_velocity_3d!(Vcx, Vcy, Vcz, F.Vx, F.Vy, F.Vz)

    out.nframes += 1
    frame = joinpath(out.outdir, @sprintf("%s_%04d", out.name, out.nframes))

    # pvtk_grid creates the directory of the blocks of the frame; created once by process 0
    # before, so that the processes do not race to create it
    me == 0 && mkpath(frame)
    MPI.Barrier(comm)

    pvtk = WriteVTK.pvtk_grid(
        frame,
        Float32.(xv),
        Float32.(yv),
        Float32.(zv);
        part = me + 1,
        extents = out.extents,
    )

    pvtk["P", WriteVTK.VTKCellData()] =
        Float32.(Array(F.P)[2:(end-1), 2:(end-1), 2:(end-1)])
    pvtk["V", WriteVTK.VTKCellData()] =
        Float32.(Array(Vcx)), Float32.(Array(Vcy)), Float32.(Array(Vcz))
    pvtk["phi", WriteVTK.VTKCellData()] = out.phi

    if me == 0
        # reopened for every frame, so that the collection on disk is complete after each
        # frame (also when a run is stopped); the first frame starts a new collection
        pvd = WriteVTK.paraview_collection(
            joinpath(out.outdir, out.name);
            append = out.nframes > 1,
        )
        pvd[t] = pvtk   # saves the frame of process 0 and the .pvtr
        WriteVTK.vtk_save(pvd)
    else
        WriteVTK.vtk_save(pvtk)
    end

    return
end
