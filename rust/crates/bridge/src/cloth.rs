//! `Cloth` for Python: the solver of bmcp-geom on raw buffers of f32 and u32.

use bmcp_geom::cloth::{Ball, Body, Cloth as Solver, Hand, Knit, pierced};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn rows<T: bytemuck::Pod>(raw: &[u8], what: &str) -> PyResult<Vec<T>> {
    if !raw.len().is_multiple_of(size_of::<T>()) {
        return Err(PyValueError::new_err(format!("{what}: the wrong number of bytes")));
    }
    Ok(bytemuck::pod_collect_to_vec(raw))
}

fn within<const K: usize>(ids: &[[u32; K]], count: usize, what: &str) -> PyResult<()> {
    if ids.iter().flatten().any(|i| *i as usize >= count) {
        return Err(PyValueError::new_err(format!("{what}: no such point")));
    }
    Ok(())
}

#[pyclass]
pub struct Cloth {
    solver: Solver,
    faces: Vec<[u32; 4]>,
}

#[pymethods]
impl Cloth {
    #[new]
    #[pyo3(signature = (points, faces, along, snug=0.9, thick=0.0045, grip=0.45, stick=0.15, gravity=9.81))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        points: &[u8],
        faces: &[u8],
        along: &[u8],
        snug: f32,
        thick: f32,
        grip: f32,
        stick: f32,
        gravity: f32,
    ) -> PyResult<Self> {
        let points: Vec<[f32; 3]> = rows(points, "points")?;
        let faces: Vec<[u32; 4]> = rows(faces, "faces")?;
        let along: Vec<f32> = rows(along, "along")?;
        within(&faces, points.len(), "faces")?;
        if along.len() != points.len() || points.is_empty() || thick <= 0.0 {
            return Err(PyValueError::new_err("along: one number for every point"));
        }
        let knit = Knit { snug, thick, grip, stick, gravity };
        Ok(Cloth { solver: Solver::new(&points, &faces, &along, knit), faces })
    }

    /// One picture on; gives the points at its end. A ball is ten numbers: from, to, radius, up.
    #[pyo3(signature = (body_from, body_to, tris, held, goal, time, ground=None, balls=None))]
    #[allow(clippy::too_many_arguments)]
    fn frame<'py>(
        &mut self,
        py: Python<'py>,
        body_from: &[u8],
        body_to: &[u8],
        tris: &[u8],
        held: &[u8],
        goal: &[u8],
        time: f32,
        ground: Option<f32>,
        balls: Option<&[u8]>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let from: Vec<[f32; 3]> = rows(body_from, "body_from")?;
        let to: Vec<[f32; 3]> = rows(body_to, "body_to")?;
        let tris: Vec<[u32; 3]> = rows(tris, "tris")?;
        let points: Vec<u32> = rows(held, "held")?;
        let goal: Vec<[f32; 3]> = rows(goal, "goal")?;
        let balls: Vec<Ball> = rows::<[f32; 10]>(balls.unwrap_or_default(), "balls")?
            .into_iter()
            .map(|b| Ball {
                from: [b[0], b[1], b[2]],
                to: [b[3], b[4], b[5]],
                radius: b[6],
                up: [b[7], b[8], b[9]],
            })
            .collect();
        within(&tris, from.len().min(to.len()), "tris")?;
        if points.iter().any(|p| *p as usize >= self.solver.x.len()) || points.len() != goal.len() {
            return Err(PyValueError::new_err("held: no such point, or no goal for it"));
        }
        if !(time > 0.0 && time < 10.0) {
            return Err(PyValueError::new_err("time: seconds, more than 0 and less than 10"));
        }
        py.detach(|| {
            let body = Body { from: &from, to: &to, tris: &tris };
            self.solver.frame(&body, &Hand { points: &points, goal: &goal }, &balls, time, ground);
        });
        Ok(PyBytes::new(py, bytemuck::cast_slice(&self.solver.x)))
    }

    fn set_grip(&mut self, grip: f32, stick: f32) {
        self.solver.set_grip(grip, stick);
    }

    /// How many edges go through a face of the cloth right now.
    fn pierced(&self) -> usize {
        pierced(&self.solver.x, &self.faces)
    }
}
