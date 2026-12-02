# API reference

## Solver

```@docs
navier_stokes_2d
```

## Bodies

```@docs
cylinder
ellipse
rectangle
triangle
no_body
body_union
body_intersection
complement
```

## Backend

`set_backend` is not exported; call it as `CutCellNavierStokes.set_backend`.

```@docs
CutCellNavierStokes.set_backend
CutCellNavierStokes.backend_info
```

## Internals

These functions are not part of the public interface and may change. They are documented here for people working on the package.

```@docs
CutCellNavierStokes.face_fraction
CutCellNavierStokes.init_decomposition_2d
CutCellNavierStokes.finalize_decomposition
CutCellNavierStokes.gather_inner
```
