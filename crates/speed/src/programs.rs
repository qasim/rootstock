//! One file for each program.

mod deep;
mod hash;
mod interp;
mod json;
mod library;
mod lz;
mod matrix;
mod msort;
mod nbody;
mod objc;
mod picture;
mod script;
mod sha256;
mod simd;
mod sort;
mod strmem;
mod tree;
mod wide;

use crate::Program;

macro_rules! all {
    ($($name:ident)*) => {
        &[$(Program { name: stringify!($name), run: $name::run }),*]
    };
}

pub(crate) const ALL: &[Program] = all![deep hash interp json library lz matrix msort nbody objc picture script sha256 simd sort strmem tree wide];
