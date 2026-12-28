/*
 *  File: gr_coordinates.hpp
 *
 *  BSD 3-Clause License
 *
 *  Copyright (c) 2020, AFD Group at UIUC
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice, this
 *     list of conditions and the following disclaimer.
 *
 *  2. Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 *  3. Neither the name of the copyright holder nor the names of its
 *     contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 *  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 *  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 *  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 *  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 *  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#pragma once

#include "decs.hpp"

#include "coordinate_embedding.hpp"
#include "kharma_utils.hpp"

// Everywhere else we can just import <parthenon/parthenon.hpp>
// Here we have to be careful of circular dependencies
// General warning to be very careful with imports/namespaces in
// this file and the others in coordinates/: it's imported many
// places in parthenon and expected to be benign
#include <coordinates/uniform_cartesian.hpp>
#include <parameter_input.hpp>

// This import should always be okay, too
#include "Kokkos_Core.hpp"

// Option to ignore coordinates entirely,
// and only use flat-space SR in Cartesian coordinates
#define FAST_CARTESIAN 0

/**
 * Replacement/extension coordinate class for Parthenon
 *
 * Parthenon's UniformCartesian coordinate class keeps, for each meshblock,
 * cell locations on a global X,Y,Z grid.
 * We map these "logically-Cartesian" coordinates to volumes of interest through a
 * CoordinateEmbedding.  GRCoordinates holds positions only: the metric lives in the
 * KGeometry package's kg.* fields, read through PackGeom.
 */
class GRCoordinates : public parthenon::UniformCartesian
{
  public:
    // Coordinate geometry & transform object: metric functions, to/from KS coordinates,
    // etc. Note we keep the actual object in GRCoordinates.  This is a royal pain to
    // implement, but ensures it will get copied device-side by C++14 Lambdas,
    // circumventing *so many* bugs
    CoordinateEmbedding coords;

    // "Full" constructors, called host-side by Parthenon
#pragma hd_warning_disable
    GRCoordinates(const parthenon::RegionSize& rs, parthenon::ParameterInput* pin);
#pragma hd_warning_disable
    GRCoordinates(const GRCoordinates& src, int coarsen);

    // Interim & copy constructors so that Parthenon can use us like a UniformCartesian
    // object, that is, host- & device-side indiscriminately
    KOKKOS_FUNCTION GRCoordinates()
        : UniformCartesian() {};
    KOKKOS_FUNCTION GRCoordinates(const GRCoordinates& src)
        : UniformCartesian(src)
        , coords(src.coords)
    {};

    // TODO(CEP) eliminate calls to this from Parthenon, grid should be const
    KOKKOS_FUNCTION GRCoordinates operator=(const GRCoordinates& src)
    {
        UniformCartesian::operator=(src);
        coords = src.coords;
        return *this;
    };

    // Correct the coordinate system name for outputs.
    // So far the only override we need.
    const char* Name() const
    {
        if (coords.is_spherical()) {
            return "TransformedSpherical";
        } else if (coords.is_transformed()) {
            return "TransformedCartesian";
        } else {
            return "UniformCartesian";
        }
    }

    // Coordinates of the GRCoordinates, i.e. "native"
    KOKKOS_INLINE_FUNCTION void coord(
        const int& k, const int& j, const int& i, const Loci& loc, GReal X[GR_DIM]) const;
    // Coordinates of the embedding system, usually r,th,phi[KS] or x1,x2,x3[Cartesian]
    KOKKOS_INLINE_FUNCTION void coord_embed(const int& k, const int& j, const int& i,
        const Loci& loc, GReal Xembed[GR_DIM]) const;
    // Coordinates in specific systems (slow!)
    KOKKOS_INLINE_FUNCTION GReal r(
        const int& k, const int& j, const int& i, const Loci& loc = Loci::center) const;
    KOKKOS_INLINE_FUNCTION GReal th(
        const int& k, const int& j, const int& i, const Loci& loc = Loci::center) const;
    KOKKOS_INLINE_FUNCTION GReal phi(
        const int& k, const int& j, const int& i, const Loci& loc = Loci::center) const;
    KOKKOS_INLINE_FUNCTION GReal x(
        const int& k, const int& j, const int& i, const Loci& loc = Loci::center) const;
    KOKKOS_INLINE_FUNCTION GReal y(
        const int& k, const int& j, const int& i, const Loci& loc = Loci::center) const;
    KOKKOS_INLINE_FUNCTION GReal z(
        const int& k, const int& j, const int& i, const Loci& loc = Loci::center) const;
};

/**
 * Function to return native coordinates on the GRCoordinates
 */
KOKKOS_INLINE_FUNCTION void GRCoordinates::coord(
    const int& k, const int& j, const int& i, const Loci& loc, Real X[GR_DIM]) const
{
    X[0] = 0;
    switch (loc) {
        case Loci::face1:
            X[1] = Xf<1>(i);
            X[2] = Xc<2>(j);
            X[3] = Xc<3>(k);
            break;
        case Loci::face2:
            X[1] = Xc<1>(i);
            X[2] = Xf<2>(j);
            X[3] = Xc<3>(k);
            break;
        case Loci::face3:
            X[1] = Xc<1>(i);
            X[2] = Xc<2>(j);
            X[3] = Xf<3>(k);
            break;
        case Loci::center:
            X[1] = Xc<1>(i);
            X[2] = Xc<2>(j);
            X[3] = Xc<3>(k);
            break;
        case Loci::corner:
            X[1] = Xf<1>(i);
            X[2] = Xf<2>(j);
            X[3] = Xf<3>(k);
            break;
        case Loci::outer_half:
            X[1] = Xc<1>(i);
            X[2] = (Xc<2>(j) + Xf<2>(j + 1)) / 2;
            X[3] = Xc<3>(k);
            break;
        case Loci::inner_half:
            X[1] = Xc<1>(i);
            X[2] = (Xc<2>(j) + Xf<2>(j)) / 2;
            X[3] = Xc<3>(k);
            break;
    }
}

// Two implementations: Fast Cartesian can skip some things
#if FAST_CARTESIAN
KOKKOS_INLINE_FUNCTION void GRCoordinates::coord_embed(
    const int& k, const int& j, const int& i, const Loci& loc, GReal Xembed[GR_DIM]) const
{
    // Only supports null transform
    coord(k, j, i, loc, Xembed);
}

// TODO this properly.  We just never call r/th/phi in Cart yet anyway
KOKKOS_INLINE_FUNCTION void r(const int& k, const int& j, const int& i) const
{
    return 0;
}
KOKKOS_INLINE_FUNCTION void th(const int& k, const int& j, const int& i) const
{
    return 0;
}
KOKKOS_INLINE_FUNCTION void phi(const int& k, const int& j, const int& i) const
{
    return 0;
}
KOKKOS_INLINE_FUNCTION void x(const int& k, const int& j, const int& i) const
{
    GReal Xembed[GR_DIM];
    coord(k, j, i, loc, Xembed);
    return Xembed[1];
}
KOKKOS_INLINE_FUNCTION void y(const int& k, const int& j, const int& i) const
{
    GReal Xembed[GR_DIM];
    coord(k, j, i, loc, Xembed);
    return Xembed[2];
}
KOKKOS_INLINE_FUNCTION void z(const int& k, const int& j, const int& i) const
{
    GReal Xembed[GR_DIM];
    coord(k, j, i, loc, Xembed);
    return Xembed[3];
}

#else

KOKKOS_INLINE_FUNCTION void GRCoordinates::coord_embed(
    const int& k, const int& j, const int& i, const Loci& loc, GReal Xembed[GR_DIM]) const
{
    GReal Xnative[GR_DIM];
    coord(k, j, i, loc, Xnative);
    coords.coord_to_embed(Xnative, Xembed);
}

// These are basically just call-throughs with coord()
// TODO should we cache, esp for e.g. floors?
KOKKOS_INLINE_FUNCTION GReal GRCoordinates::r(
    const int& k, const int& j, const int& i, const Loci& loc) const
{
    GReal Xnative[GR_DIM];
    coord(k, j, i, loc, Xnative);
    return coords.r_of(Xnative);
}
KOKKOS_INLINE_FUNCTION GReal GRCoordinates::th(
    const int& k, const int& j, const int& i, const Loci& loc) const
{
    GReal Xnative[GR_DIM];
    coord(k, j, i, loc, Xnative);
    return coords.th_of(Xnative);
}
KOKKOS_INLINE_FUNCTION GReal GRCoordinates::phi(
    const int& k, const int& j, const int& i, const Loci& loc) const
{
    GReal Xnative[GR_DIM];
    coord(k, j, i, loc, Xnative);
    return coords.phi_of(Xnative);
}
KOKKOS_INLINE_FUNCTION GReal GRCoordinates::x(
    const int& k, const int& j, const int& i, const Loci& loc) const
{
    GReal Xnative[GR_DIM];
    coord(k, j, i, loc, Xnative);
    return coords.x_of(Xnative);
}
KOKKOS_INLINE_FUNCTION GReal GRCoordinates::y(
    const int& k, const int& j, const int& i, const Loci& loc) const
{
    GReal Xnative[GR_DIM];
    coord(k, j, i, loc, Xnative);
    return coords.y_of(Xnative);
}
KOKKOS_INLINE_FUNCTION GReal GRCoordinates::z(
    const int& k, const int& j, const int& i, const Loci& loc) const
{
    GReal Xnative[GR_DIM];
    coord(k, j, i, loc, Xnative);
    return coords.z_of(Xnative);
}

#endif
