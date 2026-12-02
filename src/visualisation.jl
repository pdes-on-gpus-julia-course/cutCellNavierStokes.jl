# visualisation: velocity magnitude in the cell centres
@parallel_indices (ix, iy) function velocity_magnitude!(Vc, Vx, Vy)
    @inbounds Vc[ix, iy] = sqrt(
        (0.5 * (Vx[ix+1, iy+1] + Vx[ix+2, iy+1]))^2 +
        (0.5 * (Vy[ix+1, iy+1] + Vy[ix+1, iy+2]))^2,
    )
    return
end

# visualisation: vorticity in the interior vertices
@parallel_indices (ix, iy) function vorticity!(vort_z, Vx, Vy, dx, dy)
    @inbounds vort_z[ix, iy] =
        (Vy[ix+2, iy+2] - Vy[ix+1, iy+2]) / dx - (Vx[ix+2, iy+2] - Vx[ix+2, iy+1]) / dy
    return
end

# velocity magnitude and vorticity for the figures, on the device
function vis_fields!(Vc, vort_z, Vx, Vy, dx, dy)
    nx, ny = size(Vc)
    @launch (1:nx, 1:ny) velocity_magnitude!(Vc, Vx, Vy)
    nx > 1 && ny > 1 && @launch (1:(nx-1), 1:(ny-1)) vorticity!(vort_z, Vx, Vy, dx, dy)
    return
end

# inner values of a field with ghost layer, as a plain host Array
host_inner(A) = Array(A)[2:(end-1), 2:(end-1)]

# global inner values of the velocities and the pressure on process 0, as plain host
# arrays (`nothing` on the other processes)
function gather_fields(F::Fields2D, grid)
    Vx = gather_inner(host_inner(F.Vx), grid)
    Vy = gather_inner(host_inner(F.Vy), grid)
    P = gather_inner(host_inner(F.P), grid)
    return Vx, Vy, P
end

# figure of |V|, vorticity and pressure of the global grid with the body outline, plotted
# from host copies, and the animation recording it, on process 0 (`nothing` on the others);
# with the device buffers of the plotted fields and of the global velocities they are
# computed from (Vx_d, Vy_d, whose ghost values are not read and stay zero). Called by all
# processes: the pressure is gathered
@views function init_vis(grid, F::Fields2D, potential)
    _, _, P = gather_fields(F, grid)
    grid.me == 0 || return nothing
    nx, ny = grid.nx_g, grid.ny_g
    xc, yc, xv, yv = grid.xc_g, grid.yc_g, grid.xv_g, grid.yv_g
    # vorticity in the interior vertices and velocity magnitude in cell centres
    vort_z = @zeros(nx-1, ny-1)
    Vc = @zeros(nx, ny)
    Vx_h, Vy_h = zeros(nx+3, ny+2), zeros(nx+2, ny+3)
    Vx_d, Vy_d = Data.Array(Vx_h), Data.Array(Vy_h)
    fig = Figure(size = (600, 900))
    ax = (
        Axis(fig[1, 1][1, 1]; aspect = DataAspect(), title = "|V|"),
        Axis(fig[2, 1][1, 1]; aspect = DataAspect(), title = "Ωz"),
        Axis(fig[3, 1][1, 1]; aspect = DataAspect(), title = "P"),
    )
    plt = (
        heatmap!(ax[1], xc, yc, Array(Vc); colormap = :turbo),
        heatmap!(
            ax[2],
            xv[2:(end-1)],
            yv[2:(end-1)],
            Array(vort_z);
            colormap = :vik,
            colorrange = (-10, 10),
        ),
        heatmap!(ax[3], xc, yc, P; colormap = :roma),
    )
    # body outline: zero level of the potential
    phi_c = potential.(xc, yc')
    for i = 1:3
        if any(<=(0), phi_c) && any(>(0), phi_c)
            contour!(ax[i], xc, yc, phi_c; levels = [0.0], color = :white, linewidth = 2)
        end
        Colorbar(fig[i, 1][1, 2], plt[i])
    end
    display(fig)
    anim = VideoStream(fig)
    return (; fig, plt, anim, Vc, vort_z, Vx_h, Vy_h, Vx_d, Vy_d)
end

# update the figure from the current fields and record it as a frame of the animation;
# called by all processes (the fields are gathered), process 0 plots
@views function record_frame!(vis, F::Fields2D, grid)
    Vx, Vy, P = gather_fields(F, grid)
    grid.me == 0 || return
    (; plt, anim, Vc, vort_z, Vx_h, Vy_h, Vx_d, Vy_d) = vis
    Vx_h[2:(end-1), 2:(end-1)] .= Vx
    Vy_h[2:(end-1), 2:(end-1)] .= Vy
    copyto!(Vx_d, Vx_h)
    copyto!(Vy_d, Vy_h)
    vis_fields!(Vc, vort_z, Vx_d, Vy_d, grid.dx, grid.dy)
    plt[1][3] = Array(Vc)
    plt[2][3] = Array(vort_z)
    plt[3][3] = P
    recordframe!(anim)
    return
end

function save_animation(vis, outfile)
    mkpath(dirname(abspath(outfile)))
    save(outfile, vis.anim)
    return
end
