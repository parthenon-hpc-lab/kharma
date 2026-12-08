/*
 *  File: pack_geom.hpp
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

#include "geom_types.hpp"
#include "gr_coordinates.hpp"

/**
 * PackGeom: GRCoordinates' accessors over a geometry SparsePack.  Functions written
 * against `const GRCoordinates& G` read the kg.* fields (or the Minkowski constants)
 * through it, with their bodies unchanged.  A migration bridge: delete it once the
 * physics reads the Geom types directly.
 *
* Build it inside a kernel, one per block, from a pack made by GetGeomPack.  The kernel
 * goes in a named function template, called through Dispatch (see geom_types.hpp):
 *   template <typename Geom>
 *   TaskStatus SomeTaskGeom(MeshData<Real>* md) {
 *       const auto gpack = KGeometry::GetGeomPack<Geom>(md);
 *       par_for(..., KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
 *           const auto G = KGeometry::MakePackGeom<Geom>(gpack, b);
 *           some_function(G, ...);
 *       });
 *       return TaskStatus::complete;
 *   }
 *   TaskStatus SomeTask(MeshData<Real>* md) {
 *       return KGeometry::Dispatch(packages, [&](auto geom) {
 *           return SomeTaskGeom<decltype(geom)>(md);
 *       });
 *   }
 * It holds references to the pack and to the block's coordinates.  Never build it on
 * the host and capture it, and don't keep it past the kernel iteration that built it.
 *
 * b is the block's index in the geometry pack.  It matches the physics pack's block
 * index when both packs come from the same MeshData.
 *
 * What it serves:
 *   metric (gcov, gcon, gdet, conn, gdet_conn, lower, raise): read through the GeomSet
 *     types.  GRCoordinates' signatures have no k, so k = 0 (the fields have none);
 *     lower and raise pass their k through.
 *   positions and mesh (coord, coord_embed, r, th, phi, x, y, z, Dxc, Volume, FaceArea,
 *     CellVolume): forwarded to the block's GRCoordinates, `pos`.
 *   coords: the block's CoordinateEmbedding, so G.coords.xxx is unchanged.
 *
 * Functions that read no metric should keep taking `const GRCoordinates&` and be
 * passed G.pos.  Templated on the adapter, their member-template calls would need
 * the template keyword: G.template Dxc<1>(i).
 */
namespace KGeometry
{

template <typename GeomSet, typename Pack>
struct PackGeom {
    using Gcov = typename GeomSet::Gcov;
    using Gcon = typename GeomSet::Gcon;
    using Gdet = typename GeomSet::Gdet;
    using Conn = typename GeomSet::Conn;
    using GdetConn = typename GeomSet::GdetConn;

    const Pack& pack;
    const int b;
    const GRCoordinates& pos;           // this block's coordinates, from the pack
    const CoordinateEmbedding& coords;  // pos.coords, under the name callers use

    KOKKOS_INLINE_FUNCTION PackGeom(const Pack& pack_, const int b_)
        : pack(pack_), b(b_), pos(pack_.GetCoordinates(b_)), coords(pos.coords) {}

    // ---- Metric, through the GeomSet types ----
    KOKKOS_INLINE_FUNCTION Real gcov(const Loci loc, const int j, const int i,
        const int mu, const int nu) const
    {
        return metric<Gcov>(loc, 0, j, i, mu, nu);
    }
    KOKKOS_INLINE_FUNCTION Real gcon(const Loci loc, const int j, const int i,
        const int mu, const int nu) const
    {
        return metric<Gcon>(loc, 0, j, i, mu, nu);
    }
    KOKKOS_INLINE_FUNCTION Real gdet(const Loci loc, const int j, const int i) const
    {
        return is_half(loc) ? pack(b, Gdet(), 0, j, i, half_of(loc))
                            : pack(b, te_of(loc), Gdet(), 0, j, i);
    }
    KOKKOS_INLINE_FUNCTION Real conn(const int j, const int i, const int mu,
        const int nu, const int lam) const
    {
        return pack(b, Conn(), 0, j, i, mu, nu, lam);
    }
    KOKKOS_INLINE_FUNCTION Real gdet_conn(const int j, const int i, const int mu,
        const int nu, const int lam) const
    {
        return pack(b, GdetConn(), 0, j, i, mu, nu, lam);
    }

    // Full-matrix forms
    KOKKOS_INLINE_FUNCTION void gcov(const Loci loc, const int j, const int i,
        Real gcov_out[GR_DIM][GR_DIM]) const
    {
        DLOOP2 gcov_out[mu][nu] = metric<Gcov>(loc, 0, j, i, mu, nu);
    }
    KOKKOS_INLINE_FUNCTION void gcon(const Loci loc, const int j, const int i,
        Real gcon_out[GR_DIM][GR_DIM]) const
    {
        DLOOP2 gcon_out[mu][nu] = metric<Gcon>(loc, 0, j, i, mu, nu);
    }

    // Same loop and summation order as GRCoordinates::lower/raise
    KOKKOS_INLINE_FUNCTION void lower(const Real vcon[GR_DIM], Real vcov[GR_DIM],
        const int k, const int j, const int i, const Loci loc) const
    {
        gzero(vcov);
        DLOOP2 vcov[mu] += metric<Gcov>(loc, k, j, i, mu, nu) * vcon[nu];
    }
    KOKKOS_INLINE_FUNCTION void raise(const Real vcov[GR_DIM], Real vcon[GR_DIM],
        const int k, const int j, const int i, const Loci loc) const
    {
        gzero(vcon);
        DLOOP2 vcon[mu] += metric<Gcon>(loc, k, j, i, mu, nu) * vcov[nu];
    }

    // ---- Positions and mesh, forwarded to pos ----
    KOKKOS_INLINE_FUNCTION void coord(const int k, const int j, const int i,
        const Loci loc, GReal X[GR_DIM]) const
    {
        pos.coord(k, j, i, loc, X);
    }
    KOKKOS_INLINE_FUNCTION void coord_embed(const int k, const int j, const int i,
        const Loci loc, GReal Xembed[GR_DIM]) const
    {
        pos.coord_embed(k, j, i, loc, Xembed);
    }
    KOKKOS_INLINE_FUNCTION GReal r(const int k, const int j, const int i,
        const Loci loc = Loci::center) const { return pos.r(k, j, i, loc); }
    KOKKOS_INLINE_FUNCTION GReal th(const int k, const int j, const int i,
        const Loci loc = Loci::center) const { return pos.th(k, j, i, loc); }
    KOKKOS_INLINE_FUNCTION GReal phi(const int k, const int j, const int i,
        const Loci loc = Loci::center) const { return pos.phi(k, j, i, loc); }
    KOKKOS_INLINE_FUNCTION GReal x(const int k, const int j, const int i,
        const Loci loc = Loci::center) const { return pos.x(k, j, i, loc); }
    KOKKOS_INLINE_FUNCTION GReal y(const int k, const int j, const int i,
        const Loci loc = Loci::center) const { return pos.y(k, j, i, loc); }
    KOKKOS_INLINE_FUNCTION GReal z(const int k, const int j, const int i,
        const Loci loc = Loci::center) const { return pos.z(k, j, i, loc); }

    // Dxc is called with no index, one index, or (k, j, i): forward them all
    template <int dir, typename... Args>
    KOKKOS_INLINE_FUNCTION Real Dxc(Args... args) const
    {
        return pos.template Dxc<dir>(args...);
    }
    template <TE el>
    KOKKOS_INLINE_FUNCTION Real Volume(const int k, const int j, const int i) const
    {
        return pos.template Volume<el>(k, j, i);
    }
    template <int dir>
    KOKKOS_INLINE_FUNCTION Real FaceArea(const int k, const int j, const int i) const
    {
        return pos.template FaceArea<dir>(k, j, i);
    }
    KOKKOS_INLINE_FUNCTION Real FaceArea(const int dir, const int k, const int j,
        const int i) const
    {
        return pos.FaceArea(dir, k, j, i);
    }
    KOKKOS_INLINE_FUNCTION Real CellVolume(const int k, const int j, const int i) const
    {
        return pos.CellVolume(k, j, i);
    }

  private:
    // Loci -> TE or PolarHalf.  The branch folds away wherever loc is a constant.
    template <typename T>
    KOKKOS_FORCEINLINE_FUNCTION Real metric(const Loci loc, const int k, const int j,
        const int i, const int mu, const int nu) const
    {
        return is_half(loc) ? pack(b, T(), k, j, i, half_of(loc), mu, nu)
                            : pack(b, te_of(loc), T(), k, j, i, mu, nu);
    }
};

/**
 * Build a PackGeom without spelling out the pack type:
 *   const auto G = MakePackGeom<Geom>(gpack, b);
 */
template <typename GeomSet, typename Pack>
KOKKOS_INLINE_FUNCTION PackGeom<GeomSet, Pack> MakePackGeom(const Pack& pack, const int b)
{
    return PackGeom<GeomSet, Pack>(pack, b);
}

/**
 * Pack the GeomSet's fields from exactly this container.  The descriptor is built once
 * per (GeomSet, container type), from GeomSet::Deps (the fields; see geom_types.hpp).
 * Callers should use GetGeomPack, which picks the right container.
 */
template <typename GeomSet, typename T>
auto GetGeomPackFrom(T* rc)
{
    static auto desc =
        parthenon::MakePackDescriptorFromTypeList(typename GeomSet::Deps(), rc);
    return desc.GetPack(rc);
}

/**
 * The geometry pack for a GeomSet, on a MeshBlockData or a MeshData.
 *
 * The kg.* fields are OneCopy: every container of a block shares one copy.  But shallow
 * containers built from a variable list (e.g. the driver's boundary-sync containers)
 * don't hold them, and a pack from one of those is empty.  So always pack the base
 * container: the block's own, or for a MeshData the "base" container of the same
 * partition.  Parthenon keys those by block gids, so the block order, and so b, match.
 */
template <typename GeomSet>
auto GetGeomPack(parthenon::MeshBlockData<parthenon::Real>* rc)
{
    return GetGeomPackFrom<GeomSet>(rc->GetBlockPointer()->meshblock_data.Get().get());
}

template <typename GeomSet>
auto GetGeomPack(parthenon::MeshData<parthenon::Real>* md)
{
    // partition is -1 only for a MeshData not built from a block partition (e.g. the
    // whole-mesh "base"); use it as is.
    if (md->partition < 0) return GetGeomPackFrom<GeomSet>(md);
    return GetGeomPackFrom<GeomSet>(
        md->GetMeshPointer()->mesh_data.GetOrAdd("base", md->partition).get());
}

} // namespace KGeometry