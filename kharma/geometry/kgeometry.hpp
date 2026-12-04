/*
 *  File: kgeometry.hpp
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
#include "types.hpp"
#include "phoebus_utils/variables.hpp"

#include <parthenon/parthenon.hpp>

/**
 * Geometry stored as package fields: filled from CoordinateEmbedding (for now),
 * read through GeomReader (later). Replaces the caches in GRCoordinates.
 */
namespace KGeometry
{

/**
 * Declare the geometry fields and read options from <coordinates> and <kgeometry>
 */
std::shared_ptr<KHARMAPackage> Initialize(
    ParameterInput* pin, std::shared_ptr<Packages_t>& packages);

/**
 * Type-based names for the geometry fields, for SparsePacks:
 *   pack(b, kg::gcov(n), k, j, i)
 * The second argument is the field's name string, as registered with Parthenon.
 */
namespace kg
{
VARIABLE_CUSTOM(gcov, kg.gcov);
VARIABLE_CUSTOM(gcon, kg.gcon);
VARIABLE_CUSTOM(gdet, kg.gdet);
VARIABLE_CUSTOM(conn, kg.conn);
VARIABLE_CUSTOM(gdet_conn, kg.gdet_conn);

VARIABLE_CUSTOM(gcov_half,kg.gcov_half);
VARIABLE_CUSTOM(gcon_half, kg.gcon_half);
VARIABLE_CUSTOM(gdet_half, kg.gdet_half);
} // namespace kg

// Flat component indices into the kg.* fields.  The fields mirror the GRCoordinates
// caches, with the location folded into the component index:
//   kg.gcov, kg.gcon : (slot, mu, nu)   ->  gcov_direct(loc, j, i, mu, nu)
//   kg.gdet          : (slot)           ->  gdet_direct(loc, j, i)
//   kg.conn, kg.gdet_conn : (mu, nu, lam) -> conn_direct(j, i, mu, nu, lam)

// TopologicalElement values are not contiguous (CC=0,F1=3...,NN=9) but they map to
// slots 0-4.
constexpr int NTE_GEOM = 5;

KOKKOS_FORCEINLINE_FUNCTION int te_slot(const TE el)
{
    switch (el) {
        case TE::CC: return 0;
        case TE::F1: return 1;
        case TE::F2: return 2;
        case TE::F3: return 3;
        case TE::NN: return 4;
        default:     return -1; //edges: not stored 
    }
}

// Temporary, while kernels still use Loci; delete with Loci at the end of Phase 2.
// Half-cells have no TE. Their geometry goes in separate polar fields (2.1.3).
KOKKOS_FORCEINLINE_FUNCTION bool is_half(const Loci loc)
{
    return loc==Loci::outer_half || loc == Loci::inner_half;
}

KOKKOS_FORCEINLINE_FUNCTION TE te_of(const Loci loc)
{
    switch (loc) {
        case Loci::face1: return TE::F1;
        case Loci::face2: return TE::F2;
        case Loci::face3: return TE::F3;
        case Loci::corner: return TE::NN;
        default: return TE::CC; //center (callers skip half-cells first)
    }
}

KOKKOS_FORCEINLINE_FUNCTION int metric_idx(const TE el, const int mu, const int nu)
{
    return (te_slot(el) * GR_DIM + mu) * GR_DIM + nu;
}

KOKKOS_FORCEINLINE_FUNCTION int gdet_idx(const TE el) { return te_slot(el); }

// Polar half-cells, used only by the polar flux excision (boundaries/excise_polar_flux).
// Each pole reads one half-cell on one row: the half of its last cell toward the domain.
//     outer: Loci::outer_half at the first interior row js (inner pole)
//     inner: Loci::inner_half at the last interior row je (outer pole)
// So the kg.*_half fields have no j extent; the half determines the row.
enum class PolarHalf { outer = 0, inner = 1 };
constexpr int NHALF = 2;

KOKKOS_FORCEINLINE_FUNCTION int half_slot(const PolarHalf half) { return static_cast<int>(half); }
// Temporary, with Loci
KOKKOS_FORCEINLINE_FUNCTION PolarHalf half_of(const Loci loc)
{
    return (loc == Loci::outer_half) ? PolarHalf::outer : PolarHalf::inner;
}
KOKKOS_FORCEINLINE_FUNCTION int half_metric_idx(const PolarHalf half, const int mu, const int nu)
{
    return (half_slot(half) * GR_DIM + mu) * GR_DIM + nu;
}

KOKKOS_FORCEINLINE_FUNCTION int conn_idx(const int mu, const int nu, const int lam)
{
    return (mu * GR_DIM + nu) * GR_DIM + lam;
}

/**
 * The pack type for writing the kg.* fields of one block.
 */
using FieldPack = parthenon::SparsePack<kg::gcov, kg::gcon, kg::gdet, kg::conn, kg::gdet_conn>;
using HalfPack = parthenon::SparsePack<kg::gcov_half, kg::gcon_half, kg::gdet_half>;
/**
 * Out adapter for GeomFill: writes the kg.* package fields of one block.
 * Block-level pack, so b = 0.  Fields have one k plane, so k = 0.
 */
struct FieldOut {
    FieldPack pack;
    HalfPack half; // left empty unless excision is on
    bool have_half = false;
    int js = 0, je = 0; // block-local first and last interior rows

    // Main fields: every standard location at every point.
    // Half fields: only the one row each half-cell is used on (see PolarHalf)

    KOKKOS_FORCEINLINE_FUNCTION bool has(const Loci loc, const int j) const
    {
        if (loc == Loci::outer_half) return have_half && j == js;
        if (loc == Loci::inner_half) return have_half && j == je;
        return true;
    }
    KOKKOS_FORCEINLINE_FUNCTION Real& gcov(const Loci loc, const int j, const int i,
        const int mu, const int nu) const
    {
        return is_half(loc) ? half(0, kg::gcov_half(half_metric_idx(half_of(loc), mu, nu)), 0, 0, i)
                            : pack(0, kg::gcov(metric_idx(te_of(loc), mu, nu)), 0, j, i);
    }
    KOKKOS_FORCEINLINE_FUNCTION Real& gcon(const Loci loc, const int j, const int i,
        const int mu, const int nu) const
    {
        return is_half(loc) ? half(0, kg::gcon_half(half_metric_idx(half_of(loc), mu, nu)), 0, 0, i)
                            : pack(0, kg::gcon(metric_idx(te_of(loc), mu, nu)), 0, j, i);
    }
    KOKKOS_FORCEINLINE_FUNCTION Real& gdet(const Loci loc, const int j, const int i) const
    {
        return is_half(loc) ? half(0, kg::gdet_half(half_slot(half_of(loc))), 0, 0, i)
                            : pack(0, kg::gdet(gdet_idx(te_of(loc))), 0, j, i);
    }
    KOKKOS_FORCEINLINE_FUNCTION Real& conn(const int j, const int i, const int mu,
        const int nu, const int lam) const
    { return pack(0, kg::conn(conn_idx(mu, nu, lam)), 0, j, i); }
    KOKKOS_FORCEINLINE_FUNCTION Real& gdet_conn(const int j, const int i, const int mu,
        const int nu, const int lam) const
    { return pack(0, kg::gdet_conn(conn_idx(mu, nu, lam)), 0, j, i); }
};

/**
 * Fill one block's geometry fields.  Registered as Parthenon's InitMeshBlockUserData,
 * so it runs at initialization (before problem generation), restart, and for every
 * block after each remesh/load balance.
 */
void SetGeometryBlock(MeshBlock* pmb, ParameterInput* pin);

/**
 * Compare one block's fields against its GRCoordinates caches.  Throws on mismatch.
 */
void VerifyBlock(MeshBlockData<Real>* rc);

/**
 * Read one block's geometry through the Geom types chosen by Dispatch, at every
 * location, every k and the polar half-cells, and compare against its GRCoordinates
 * caches.  Throws on mismatch.
 */
void VerifyTypes(MeshBlockData<Real>* rc);

/**
 * Read one block's geometry through PackGeom, the GRCoordinates-style adapter, and
 * compare every accessor against GRCoordinates' own: metric (scalar and full-matrix),
 * lower/raise, connections, positions and mesh.  Throws on mismatch.
 */
void VerifyAdapter(MeshBlockData<Real>* rc);

} //namespace KGeometry
