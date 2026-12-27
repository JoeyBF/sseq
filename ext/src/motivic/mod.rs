//! $\mathrm{Ext}$ over the $\mathbb{C}$-motivic Steenrod algebra by lifting from $A_\mathbb{C}/\tau$.

pub mod cochain;
mod cohomology;
pub mod equation;
pub mod lift;
pub mod minimal;
pub mod partial;
pub mod resolution;
pub mod retract;
pub mod tau_one;
pub mod ring;
pub mod tensored;
pub mod transfer;

#[cfg(test)]
mod tests;

pub use self::{
    cohomology::{Class, Cocycle, Cohomology},
    lift::{ClassMap, Differential, MotivicLift, NullHomotopy},
    minimal::Minimal,
    resolution::{Element, MotivicResolution},
    retract::Retract,
    ring::MotivicProducts,
    tensored::Tensored,
};
