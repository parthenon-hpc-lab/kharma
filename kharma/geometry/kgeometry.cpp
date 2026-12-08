/*
 *  File: kgeometry.cpp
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
#include "kgeometry.hpp"
#include "geom_types.hpp"
#include "pack_geom.hpp"
#include "config.hpp"
#include "geometry_fill.hpp"

std::shared_ptr<KHARMAPackage> KGeometry::Initialize(
    ParameterInput* pin, std::shared_ptr<Packages_t>& packages)
{
    auto pkg = std::make_shared<KHARMAPackage>("KGeometry");
    Params& params = pkg->AllParams();

    // Same options GRCoordinates reads, so both paths agree
    const int connection_average_points =
        pin->GetOrAddInteger("coordinates", "connection_average_points", 1);
    if (connection_average_points % 2 == 0 || connection_average_points < 1)
        throw std::invalid_argument("connection_average_points must be positive and odd!");
    params.Add("connection_average_points", connection_average_points);
    params.Add("correct_connections",
        pin->GetOrAddBoolean("coordinates", "correct_connections", false));

    // Compare fields against GRCoordinates caches after every fill
    params.Add("verify", pin->GetOrAddBoolean("kgeometry", "verify", false));
    const bool excise_polar_flux =
        pin->GetOrAddBoolean("boundaries", "excise_polar_flux", false);
    params.Add("excise_polar_flux", excise_polar_flux);

    // Flat Cartesian Minkowski needs no stored geometry: the metric is the constant
    // eta everywhere.  Kernels will read it from dependency-free virtual variables
    // (Phase 2.3).  Decided at runtime from the same <coordinates> options
    // GRCoordinates reads, replacing the compile-time FAST_CARTESIAN switch.
    const bool minkowski = CoordinateEmbedding(pin).is_cart_minkowski();
    params.Add("minkowski", minkowski);
    if (minkowski && params.Get<bool>("verify"))
        std::cout << "KGeometry verify: Cartesian Minkowski, no geometry fields to check"
                  << std::endl;

#if !FAST_CARTESIAN
    // Geometry cache size per block, computed exactly as in the GRCoordinates
    // constructor: total zones including ghosts in nontrivial directions, else 1.
    // There are no blocks yet, so read the block size from the input deck
    // (Parthenon uses the whole mesh as one block if <parthenon/meshblock> is absent).
    auto block_nx = [pin](const std::string& dir) {
        const int mesh_nx = pin->GetInteger("parthenon/mesh", dir);
        return pin->DoesParameterExist("parthenon/meshblock", dir)
                   ? pin->GetInteger("parthenon/meshblock", dir)
                   : mesh_nx;
    };
    const int nx1 = block_nx("nx1"), nx2 = block_nx("nx2");
    const int n1 = nx1 > 1 ? nx1 + 2 * Globals::nghost : 1;
    const int n2 = nx2 > 1 ? nx2 + 2 * Globals::nghost : 1;
    params.Add("n1", n1);
    params.Add("n2", n2);

    if (!minkowski) {
        // Not Cell: these have no k index, and must not be picked up by flag-based packs.
        // Not Restart: they are refilled at every structural event.
        const std::vector<MetadataFlag> flags = {Metadata::Derived, Metadata::OneCopy};
        // Shapes are {i, j, k, components}, i fastest.  Faces/corners need the extra +1.
        const int nmetric = NTE_GEOM * GR_DIM * GR_DIM; 
        const int nconn = GR_DIM * GR_DIM * GR_DIM;
        pkg->AddField<kg::gcov>(Metadata(flags, std::vector<int>{n1 + 1, n2 + 1, 1, nmetric}));
        pkg->AddField<kg::gcon>(Metadata(flags, std::vector<int>{n1 + 1, n2 + 1, 1, nmetric}));
        pkg->AddField<kg::gdet>(Metadata(flags, std::vector<int>{n1 + 1, n2 + 1, 1, NTE_GEOM}));
        // Connections exist only at cell centers, as in GRCoordinates
        pkg->AddField<kg::conn>(Metadata(flags, std::vector<int>{n1, n2, 1, nconn}));
        pkg->AddField<kg::gdet_conn>(Metadata(flags, std::vector<int>{n1, n2, 1, nconn}));
        // Polar half-cells, only when the excision that reads them is on.
        // One row per half (see PolarHalf), so j has extent 1.  i is n1 + 1 like the main
        // fields, because fill_point visits i = n1.
        if (excise_polar_flux) {
            const int nhalf_metric = NHALF * GR_DIM * GR_DIM;
            pkg->AddField<kg::gcov_half>(Metadata(flags, std::vector<int>{n1 + 1, 1, 1, nhalf_metric}));
            pkg->AddField<kg::gcon_half>(Metadata(flags, std::vector<int>{n1 + 1, 1, 1, nhalf_metric}));
            pkg->AddField<kg::gdet_half>(Metadata(flags, std::vector<int>{n1 + 1, 1, 1, NHALF}));
        }
    }
#endif

    return pkg;
}

// Pack this block's geometry fields by type
static KGeometry::FieldOut GetFieldOut(MeshBlockData<Real>* rc)
{
    using namespace KGeometry;
    const auto& params = rc->GetBlockPointer()->packages.Get("KGeometry")->AllParams();
    static auto desc =
        parthenon::MakePackDescriptor<kg::gcov, kg::gcon, kg::gdet, kg::conn, kg::gdet_conn>(rc);

    FieldOut out;
    out.pack = desc.GetPack(rc);
    const int n2 = params.Get<int>("n2");
    out.js = (n2 > 1) ? Globals::nghost : 0;
    out.je = (n2 > 1) ? n2 - Globals::nghost - 1 : 0;
    if (params.Get<bool>("excise_polar_flux")) {
        static auto hdesc =
            parthenon::MakePackDescriptor<kg::gcov_half, kg::gcon_half, kg::gdet_half>(rc);
        out.half = hdesc.GetPack(rc);
        out.have_half = true;
    }
    return out;
}

void KGeometry::SetGeometryBlock(MeshBlock* pmb, ParameterInput* pin)
{
#if !FAST_CARTESIAN
    auto rc = pmb->meshblock_data.Get().get();
    const auto& params = pmb->packages.Get("KGeometry")->AllParams();
    const bool verify = params.Get<bool>("verify");
    if (params.Get<bool>("minkowski")) {  // no geometry fields to fill
        if (verify) {
            VerifyTypes(rc);
            VerifyAdapter(rc);
        }
        return;
    }
    const int n1 = params.Get<int>("n1");
    const int n2 = params.Get<int>("n2");
    const int connection_average_points = params.Get<int>("connection_average_points");

    // Metric source.  For now, the block's GRCoordinates: its coord() for positions and
    // its CoordinateEmbedding for the metric.  This is the swap point for later sources.
    const GRCoordinates G = pmb->coords;
    PARTHENON_REQUIRE(G.n1 == n1 && G.n2 == n2,
        "KGeometry field size does not match GRCoordinates cache size!");

    const FieldOut out = GetFieldOut(rc);
    // MDRange (pmb->par_for), not DEFAULT_LOOP_PATTERN, on purpose: it matches the
    // GRCoordinates fill, so the compiled code and the results agree bit for bit and
    // verify can test exact equality.  A flat-range loop compiles differently (FMA,
    // vectorization) and differs in the last bits, which the McKinney correction
    // amplifies to ~1e-14 in gdet_conn.  Switch to DEFAULT_LOOP_PATTERN in Phase 3,
    // once the GRCoordinates caches are gone.
    pmb->par_for("kgeometry_fill", 0, n2, 0, n1,
        KOKKOS_LAMBDA(const int& j, const int& i)
        {
            GeomFill::fill_point(G, connection_average_points, n1, n2, j, i, out);
        });
    if (params.Get<bool>("correct_connections")) {
        pmb->par_for("kgeometry_correct_connections",
            0, n2-1, 0, n1-1,
            KOKKOS_LAMBDA(const int& j, const int& i)
            {
                GeomFill::correct_connections_point(G, j, i, out);
            });
    }

    if (verify){
        VerifyBlock(rc);
        VerifyTypes(rc);
        VerifyAdapter(rc);
    }
#endif
}

// Equal, counting NaN == NaN (both paths compute the same thing, NaNs included)
KOKKOS_FORCEINLINE_FUNCTION bool same(const Real a, const Real b)
{
    return a == b || (a != a && b != b);
}

void KGeometry::VerifyBlock(MeshBlockData<Real>* rc)
{
#if !FAST_CARTESIAN
    MeshBlock* pmb = rc->GetBlockPointer();
    const auto& params = pmb->packages.Get("KGeometry")->AllParams();
    const int n1 = params.Get<int>("n1");
    const int n2 = params.Get<int>("n2");
    const GRCoordinates G = pmb->coords;
    const FieldOut f = GetFieldOut(rc);

    int nbad = 0;
    parthenon::par_reduce(parthenon::loop_pattern_mdrange_tag, "kgeometry_verify",
        DevExecSpace(), 0, n2, 0, n1,
        KOKKOS_LAMBDA(const int j, const int i, int& lbad)
        {
            for (int iloc = 0; iloc < NLOC; iloc++) {
                const Loci loc = (Loci)iloc;
                if (!f.has(loc, j)) continue;
                if (!same(f.gdet(loc, j, i), G.gdet_direct(loc, j, i))) lbad++;
                DLOOP2 {
                    if (!same(f.gcov(loc, j, i, mu, nu), G.gcov_direct(loc, j, i, mu, nu)))
                        lbad++;
                    if (!same(f.gcon(loc, j, i, mu, nu), G.gcon_direct(loc, j, i, mu, nu)))
                        lbad++;
                }
            }
            if (i < n1 && j < n2) {
                DLOOP3 {
                    if (!same(f.conn(j, i, mu, nu, lam), G.conn_direct(j, i, mu, nu, lam)))
                        lbad++;
                    if (!same(f.gdet_conn(j, i, mu, nu, lam),
                            G.gdet_conn_direct(j, i, mu, nu, lam)))
                        lbad++;
                }
            }
        },
        nbad);

    std::cout << "KGeometry verify: block " << pmb->gid << " (" << n1 << "x" << n2
              << "): " << nbad << " mismatches" << std::endl;
    if (nbad > 0) throw std::runtime_error("KGeometry fields differ from GRCoordinates!");
#endif
}

#if !FAST_CARTESIAN
namespace KGeometry
{
namespace
{
// The kernels of VerifyTypes and VerifyAdapter, one instance per geometry set.  They are
// named function templates called through Dispatch, not code inside Dispatch's generic
// lambda, because CUDA does not allow a device lambda inside a generic lambda.
// Each returns its number of mismatches.

template <typename Geom>
int VerifyTypesGeom(MeshBlockData<Real>* rc, const GRCoordinates& G, const int n1,
    const int n2, const int n3, const bool have_half, const int js, const int je)
{
    using Gcov = typename Geom::Gcov;
    using Gcon = typename Geom::Gcon;
    using Gdet = typename Geom::Gdet;
    using Conn = typename Geom::Conn;
    using GdetConn = typename Geom::GdetConn;
    const auto pack = GetGeomPack<Geom>(rc);

    int nbad = 0;
    parthenon::par_reduce(parthenon::loop_pattern_mdrange_tag, "kgeometry_verify_types",
        DevExecSpace(), 0, n3 - 1, 0, n2 - 1, 0, n1 - 1,
        KOKKOS_LAMBDA(const int k, const int j, const int i, int& lbad)
        {
            const TE tes[NTE_GEOM] = {TE::CC, TE::F1, TE::F2, TE::F3, TE::NN};
            const Loci locs[NTE_GEOM] = {
                Loci::center, Loci::face1, Loci::face2, Loci::face3, Loci::corner};

            // Every standard location, through the TE overloads
            for (int s = 0; s < NTE_GEOM; s++) {
                if (!same(pack(0, tes[s], Gdet(), k, j, i), G.gdet_direct(locs[s], j, i)))
                    lbad++;
                DLOOP2 {
                    if (!same(pack(0, tes[s], Gcov(), k, j, i, mu, nu),
                            G.gcov_direct(locs[s], j, i, mu, nu)))
                        lbad++;
                    if (!same(pack(0, tes[s], Gcon(), k, j, i, mu, nu),
                            G.gcon_direct(locs[s], j, i, mu, nu)))
                        lbad++;
                }
            }

            // The cell-center shorthand (no TE)
            if (!same(pack(0, Gdet(), k, j, i), G.gdet_direct(Loci::center, j, i)))
                lbad++;
            DLOOP2 {
                if (!same(pack(0, Gcov(), k, j, i, mu, nu),
                        G.gcov_direct(Loci::center, j, i, mu, nu)))
                    lbad++;
                if (!same(pack(0, Gcon(), k, j, i, mu, nu),
                        G.gcon_direct(Loci::center, j, i, mu, nu)))
                    lbad++;
            }

            // Connections, cell centers only
            DLOOP3 {
                if (!same(pack(0, Conn(), k, j, i, mu, nu, lam),
                        G.conn_direct(j, i, mu, nu, lam)))
                    lbad++;
                if (!same(pack(0, GdetConn(), k, j, i, mu, nu, lam),
                        G.gdet_conn_direct(j, i, mu, nu, lam)))
                    lbad++;
            }

            // Polar half-cells, on the one row each is stored for
            if (have_half && j == js) {
                if (!same(pack(0, Gdet(), k, j, i, PolarHalf::outer),
                        G.gdet_direct(Loci::outer_half, j, i)))
                    lbad++;
                DLOOP2 {
                    if (!same(pack(0, Gcov(), k, j, i, PolarHalf::outer, mu, nu),
                            G.gcov_direct(Loci::outer_half, j, i, mu, nu)))
                        lbad++;
                    if (!same(pack(0, Gcon(), k, j, i, PolarHalf::outer, mu, nu),
                            G.gcon_direct(Loci::outer_half, j, i, mu, nu)))
                        lbad++;
                }
            }
            if (have_half && j == je) {
                if (!same(pack(0, Gdet(), k, j, i, PolarHalf::inner),
                        G.gdet_direct(Loci::inner_half, j, i)))
                    lbad++;
                DLOOP2 {
                    if (!same(pack(0, Gcov(), k, j, i, PolarHalf::inner, mu, nu),
                            G.gcov_direct(Loci::inner_half, j, i, mu, nu)))
                        lbad++;
                    if (!same(pack(0, Gcon(), k, j, i, PolarHalf::inner, mu, nu),
                            G.gcon_direct(Loci::inner_half, j, i, mu, nu)))
                        lbad++;
                }
            }
        },
        nbad);
    return nbad;
}

template <typename Geom>
int VerifyAdapterGeom(MeshBlockData<Real>* rc, const GRCoordinates& G, const int n1,
    const int n2, const int n3, const bool have_half, const int js, const int je)
{
    const auto gpack = GetGeomPack<Geom>(rc);

    int nbad = 0;
    parthenon::par_reduce(parthenon::loop_pattern_mdrange_tag,
        "kgeometry_verify_adapter", DevExecSpace(),
        0, n3 - 1, 0, n2 - 1, 0, n1 - 1,
        KOKKOS_LAMBDA(const int k, const int j, const int i, int& lbad)
        {
            const auto A = MakePackGeom<Geom>(gpack, 0);

            // Metric, at every location the adapter serves on this row
            for (int iloc = 0; iloc < NLOC; iloc++) {
                const Loci loc = (Loci)iloc;
                if (loc == Loci::outer_half && !(have_half && j == js)) continue;
                if (loc == Loci::inner_half && !(have_half && j == je)) continue;

                // Scalar forms
                if (!same(A.gdet(loc, j, i), G.gdet(loc, j, i))) lbad++;
                DLOOP2 {
                    if (!same(A.gcov(loc, j, i, mu, nu), G.gcov(loc, j, i, mu, nu)))
                        lbad++;
                    if (!same(A.gcon(loc, j, i, mu, nu), G.gcon(loc, j, i, mu, nu)))
                        lbad++;
                }

                // Full-matrix forms
                Real a4[GR_DIM][GR_DIM], g4[GR_DIM][GR_DIM];
                A.gcov(loc, j, i, a4);
                G.gcov(loc, j, i, g4);
                DLOOP2 if (!same(a4[mu][nu], g4[mu][nu])) lbad++;
                A.gcon(loc, j, i, a4);
                G.gcon(loc, j, i, g4);
                DLOOP2 if (!same(a4[mu][nu], g4[mu][nu])) lbad++;

                // lower and raise, on a fixed test vector
                const Real v[GR_DIM] = {1.0, 0.5, -0.25, 0.125};
                Real av[GR_DIM], gv[GR_DIM];
                A.lower(v, av, k, j, i, loc);
                G.lower(v, gv, k, j, i, loc);
                for (int mu = 0; mu < GR_DIM; mu++) if (!same(av[mu], gv[mu])) lbad++;
                A.raise(v, av, k, j, i, loc);
                G.raise(v, gv, k, j, i, loc);
                for (int mu = 0; mu < GR_DIM; mu++) if (!same(av[mu], gv[mu])) lbad++;
            }

            // Connections, cell centers only
            DLOOP3 {
                if (!same(A.conn(j, i, mu, nu, lam), G.conn(j, i, mu, nu, lam)))
                    lbad++;
                if (!same(A.gdet_conn(j, i, mu, nu, lam), G.gdet_conn(j, i, mu, nu, lam)))
                    lbad++;
            }

            // Positions and mesh.  These are forwarded, so they check that the
            // adapter got this block's coordinates from the pack.
            GReal ax[GR_DIM], gx[GR_DIM];
            A.coord(k, j, i, Loci::face1, ax);
            G.coord(k, j, i, Loci::face1, gx);
            for (int mu = 0; mu < GR_DIM; mu++) if (!same(ax[mu], gx[mu])) lbad++;
            A.coord_embed(k, j, i, Loci::corner, ax);
            G.coord_embed(k, j, i, Loci::corner, gx);
            for (int mu = 0; mu < GR_DIM; mu++) if (!same(ax[mu], gx[mu])) lbad++;
            if (!same(A.r(k, j, i), G.r(k, j, i))) lbad++;
            if (!same(A.th(k, j, i, Loci::face2), G.th(k, j, i, Loci::face2))) lbad++;
            // A's type depends on Geom, so its member templates need `template`
            if (!same(A.template Dxc<1>(), G.Dxc<1>())) lbad++;
            if (!same(A.template Dxc<2>(j), G.Dxc<2>(j))) lbad++;
            if (!same(A.template Dxc<3>(k, j, i), G.Dxc<3>(k, j, i))) lbad++;
            if (!same(A.template Volume<TE::F1>(k, j, i), G.Volume<TE::F1>(k, j, i)))
                lbad++;
            if (!same(A.template Volume<TE::E3>(k, j, i), G.Volume<TE::E3>(k, j, i)))
                lbad++;
            if (!same(A.template FaceArea<X2DIR>(k, j, i), G.FaceArea<X2DIR>(k, j, i)))
                lbad++;
            if (!same(A.FaceArea(X3DIR, k, j, i), G.FaceArea(X3DIR, k, j, i))) lbad++;
            if (!same(A.CellVolume(k, j, i), G.CellVolume(k, j, i))) lbad++;
            if (A.coords.is_spherical() != G.coords.is_spherical()) lbad++;
        },
        nbad);
    return nbad;
}

} // namespace
} // namespace KGeometry
#endif

void KGeometry::VerifyTypes(MeshBlockData<Real>* rc)
{
#if !FAST_CARTESIAN
    MeshBlock* pmb = rc->GetBlockPointer();
    const auto& params = pmb->packages.Get("KGeometry")->AllParams();
    const int n1 = params.Get<int>("n1");
    const int n2 = params.Get<int>("n2");
    const bool minkowski = params.Get<bool>("minkowski");
    const bool have_half = params.Get<bool>("excise_polar_flux") && !minkowski;
    const int js = (n2 > 1) ? Globals::nghost : 0;
    const int je = (n2 > 1) ? n2 - Globals::nghost - 1 : 0;
    // Every k, to check that the types accept and ignore it
    const int n3 = pmb->cellbounds.ncellsk(IndexDomain::entire);
    const GRCoordinates G = pmb->coords;

    const int nbad = Dispatch(pmb->packages, [&](auto geom) {
        return VerifyTypesGeom<decltype(geom)>(rc, G, n1, n2, n3, have_half, js, je);
    });

    std::cout << "KGeometry verify types: block " << pmb->gid << " ("
              << (minkowski ? "Minkowski" : "cached") << ", " << n1 << "x" << n2 << "x" << n3
              << "): " << nbad << " mismatches" << std::endl;
    if (nbad > 0) throw std::runtime_error("KGeometry types differ from GRCoordinates!");
#endif
}

void KGeometry::VerifyAdapter(MeshBlockData<Real>* rc)
{
#if !FAST_CARTESIAN
    MeshBlock* pmb = rc->GetBlockPointer();
    const auto& params = pmb->packages.Get("KGeometry")->AllParams();
    const int n1 = params.Get<int>("n1");
    const int n2 = params.Get<int>("n2");
    const bool minkowski = params.Get<bool>("minkowski");
    const bool have_half = params.Get<bool>("excise_polar_flux") && !minkowski;
    const int js = (n2 > 1) ? Globals::nghost : 0;
    const int je = (n2 > 1) ? n2 - Globals::nghost - 1 : 0;
    const int n3 = pmb->cellbounds.ncellsk(IndexDomain::entire);
    // The reference: GRCoordinates' own public accessors, the API the adapter replaces
    const GRCoordinates G = pmb->coords;

    const int nbad = Dispatch(pmb->packages, [&](auto geom) {
        return VerifyAdapterGeom<decltype(geom)>(rc, G, n1, n2, n3, have_half, js, je);
    });

    std::cout << "KGeometry verify adapter: block " << pmb->gid << " ("
              << (minkowski ? "Minkowski" : "cached") << ", " << n1 << "x" << n2 << "x" << n3
              << "): " << nbad << " mismatches" << std::endl;
    if (nbad > 0) throw std::runtime_error("KGeometry adapter differs from GRCoordinates!");
#endif
}