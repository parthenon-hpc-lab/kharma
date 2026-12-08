/*
 *  File: geom_types.hpp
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

#include "kgeometry.hpp"

/**
 * Geometry as type-based (virtual) variables, read through SparsePacks:
 *   pack(b, el, Geom::Gcov(), k, j, i, mu, nu)                 location el (TE)
 *   pack(b, Geom::Gcov(), k, j, i, mu, nu)                     cell center
 *   pack(b, Geom::Gcov(), k, j, i, PolarHalf::outer, mu, nu)   polar half-cell
 * Gdet takes no (mu, nu); Conn and GdetConn take (mu, nu, lam) at cell centers only.
 *
 * k is always passed and ignored for now: the fields are X3-independent.
 * Values are read-only (returned by value); only the fill writes geometry.
 * Build pack descriptors from Geom::Deps (the fields), not from the types themselves.
 */
namespace KGeometry
{
using parthenon::variable_names::virtual_variable_t;

// ---- Cached: reads the kg.* fields ----
namespace Cached
{
struct Gcov : virtual_variable_t<kg::gcov, kg::gcov_half> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const TE el, const int k,
        const int j, const int i, const int mu, const int nu) const
    { return p(b, kg::gcov(metric_idx(el, mu, nu)), 0, j, i); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i, const int mu, const int nu) const
    { return evaluate(p, b, TE::CC, k, j, i, mu, nu); }
    // j is implied by the half (see PolarHalf)
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i, const PolarHalf h, const int mu, const int nu) const
    { return p(b, kg::gcov_half(half_metric_idx(h, mu, nu)), 0, 0, i); }
};

struct Gcon : virtual_variable_t<kg::gcon, kg::gcon_half> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const TE el, const int k,
        const int j, const int i, const int mu, const int nu) const
    { return p(b, kg::gcon(metric_idx(el, mu, nu)), 0, j, i); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i, const int mu, const int nu) const
    { return evaluate(p, b, TE::CC, k, j, i, mu, nu); }
    // j is implied by the half (see PolarHalf)
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i, const PolarHalf h, const int mu, const int nu) const
    { return p(b, kg::gcon_half(half_metric_idx(h, mu, nu)), 0, 0, i); }
};

struct Gdet : virtual_variable_t<kg::gdet, kg::gdet_half> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const TE el, const int k,
        const int j, const int i) const
    { return p(b, kg::gdet(gdet_idx(el)), 0, j, i); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i) const
    { return evaluate(p, b, TE::CC, k, j, i); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i, const PolarHalf h) const
    { return p(b, kg::gdet_half(half_slot(h)), 0, 0, i); }
};

struct Conn : virtual_variable_t<kg::conn> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i, const int mu, const int nu, const int lam) const
    { return p(b, kg::conn(conn_idx(mu, nu, lam)), 0, j, i); }
};

struct GdetConn : virtual_variable_t<kg::gdet_conn> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P& p, const int b, const int k, const int j,
        const int i, const int mu, const int nu, const int lam) const
    { return p(b, kg::gdet_conn(conn_idx(mu, nu, lam)), 0, j, i); }
};

} // namespace Cached

// ---- Minkowski: constants, no fields ----
namespace Minkowski
{
KOKKOS_FORCEINLINE_FUNCTION Real eta(const int mu, const int nu)
{
    return (mu != nu) ? 0. : ((mu == 0) ? -1. : 1.);
}

struct Gcov : virtual_variable_t<> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const TE, const int,
        const int, const int, const int mu, const int nu) const { return eta(mu, nu); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int, const int mu, const int nu) const { return eta(mu, nu); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int, const PolarHalf, const int mu, const int nu) const { return eta(mu, nu); }
};

struct Gcon : virtual_variable_t<> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const TE, const int,
        const int, const int, const int mu, const int nu) const { return eta(mu, nu); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int, const int mu, const int nu) const { return eta(mu, nu); }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int, const PolarHalf, const int mu, const int nu) const { return eta(mu, nu); }
};

struct Gdet : virtual_variable_t<> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const TE, const int,
        const int, const int) const { return 1.; }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int) const { return 1.; }
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int, const PolarHalf) const { return 1.; }
};

struct Conn : virtual_variable_t<> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int, const int, const int, const int) const { return 0.; }
};

struct GdetConn : virtual_variable_t<> {
    template <typename P>
    KOKKOS_INLINE_FUNCTION Real evaluate(const P&, const int, const int, const int,
        const int, const int, const int, const int) const { return 0.; }
};

} // namespace Minkowski

// ---- Geometry sets: one name per quantity, chosen as a whole ----
// Deps: the fields to put in a pack descriptor.  Never list the types themselves:
// Parthenon can't expand a type with no dependencies (the Minkowski ones).
struct CachedGeom {
    using Gcov = Cached::Gcov;
    using Gcon = Cached::Gcon;
    using Gdet = Cached::Gdet;
    using Conn = Cached::Conn;
    using GdetConn = Cached::GdetConn;
    // Half fields are listed even when excision is off: unregistered, they pack nothing
    using Deps = parthenon::TypeList<kg::gcov, kg::gcon, kg::gdet, kg::conn, kg::gdet_conn,
                                     kg::gcov_half, kg::gcon_half, kg::gdet_half>;
};
struct MinkowskiGeom {
    using Gcov = Minkowski::Gcov;
    using Gcon = Minkowski::Gcon;
    using Gdet = Minkowski::Gdet;
    using Conn = Minkowski::Conn;
    using GdetConn = Minkowski::GdetConn;
    // Reads no fields.  kg::gcov is only there so the descriptor isn't empty;
    // unregistered under Minkowski, it packs nothing.
    using Deps = parthenon::TypeList<kg::gcov>;
};

/**
 * Pick the geometry set once, on the host, outside any kernel, and return what f returns:
 *   return KGeometry::Dispatch(packages, [&](auto geom) {
 *       return SomeTaskGeom<decltype(geom)>(md);
 *   });
 * Keep kernels out of f itself.  Put them in a named function template (SomeTaskGeom
 * above) and call that: CUDA does not allow a device lambda (KOKKOS_LAMBDA) to be defined
 * inside a generic lambda.
 */
template <typename F>
auto Dispatch(const Packages_t& packages, F&& f)
{
    if (packages.Get("KGeometry")->Param<bool>("minkowski")) return f(MinkowskiGeom{});
    return f(CachedGeom{});
}
} // namespace KGeometry