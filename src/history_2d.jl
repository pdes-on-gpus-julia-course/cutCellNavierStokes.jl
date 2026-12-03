# Time series recorded during a run: the flow rate and the velocity at probe points.

# local cell containing the point (x, y), or `nothing` if another process owns it; points
# outside the channel are moved to the nearest cell
function probe_cell_2d(x, y, grid)
    (; lx, ly, dx, dy, nx, ny, nx_g, ny_g, ox, oy) = grid
    i = clamp(floor(Int, (x + lx / 2) / dx) + 1, 1, nx_g) - ox
    j = clamp(floor(Int, (y + ly / 2) / dy) + 1, 1, ny_g) - oy
    return (1 <= i <= nx && 1 <= j <= ny) ? (i, j) : nothing
end

# storage for `nt` time steps; `probes` is a collection of points (x, y)
function init_history_2d(probes, grid, nt)
    cells = [probe_cell_2d(x, y, grid) for (x, y) in probes]
    np = length(cells)
    return (; cells, t = zeros(nt), Q = zeros(nt), Vx = zeros(nt, np), Vy = zeros(nt, np))
end

# flow rate through the inlet and the velocity in the centre of the probe cells (mean of
# the two faces) after time step `it`. Every value is reduced on the device of the process
# that owns it and summed over the processes, the others contribute zero
@views function record_history_2d!(h, it, t, F::Fields2D, ops, grid)
    (; dy, ny, inlet, comm) = grid
    h.t[it] = t
    Q = inlet ? dy * sum(ops.omega_x_d[1, :] .* F.Vx[2, 2:(ny+1)]) : 0.0
    h.Q[it] = global_sum(Q, comm)

    for (k, cell) in enumerate(h.cells)
        Vx = Vy = 0.0
        if cell !== nothing
            i, j = cell
            Vx = sum(F.Vx[(i+1):(i+2), j+1]) / 2
            Vy = sum(F.Vy[i+1, (j+1):(j+2)]) / 2
        end
        h.Vx[it, k] = global_sum(Vx, comm)
        h.Vy[it, k] = global_sum(Vy, comm)
    end

    return
end
