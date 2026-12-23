/*
VoxLat-R Tasks R4 and R5: fully developed heat transfer at constant wall heat flux in a periodic lattice.

T = G z + theta with theta periodic. For a unit kinematic wall flux q on one wall patch (all others adiabatic) solves
    div(phi theta) = div(alphaEff grad theta) - G u_z,      G = q A / integral of u_z dV
for every wall patch in "heated" and every Prandtl number, on the flow field of the latest time (time mean if present).
Wall temperature: cell value plus Kader's (1981) all-y+ temperature law, which is linear for resolved walls.
Prints lines "RESULT ..." that voxlat.rocket.cfd reads. With "slice yes" the cells cut by the plane y = 0.25 are written to
slice_<processor>.txt: x z u_z and theta of every heated wall for the middle Prandtl number.
*/
#include "fvCFD.H"
#include "fixedGradientFvPatchFields.H"
#include "wallFvPatch.H"
#include "OFstream.H"

static autoPtr<volScalarField> readOptional(const word& name, const fvMesh& mesh)
{
    IOobject io(name, mesh.time().timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE);
    if (io.typeHeaderOk<volScalarField>(true)) return autoPtr<volScalarField>::New(io, mesh);
    return nullptr;
}

static scalar kader(const scalar yp, const scalar Pr)
{
    const scalar G = 0.01*pow4(Pr*yp)/(1 + 5*pow3(Pr)*yp);
    const scalar beta = sqr(3.85*Foam::cbrt(Pr) - 1.3) + 2.12*Foam::log(Pr);
    return Pr*yp*Foam::exp(-G) + (2.12*Foam::log(1 + yp) + beta)*Foam::exp(-1/max(G, 1e-12));
}

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    instantList times = runTime.times();
    runTime.setTime(times.last(), times.size() - 1);
    #include "createMesh.H"

    IOdictionary dict(IOobject("thetaDict", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE));
    const scalar nu(dict.get<scalar>("nu")), Prt(dict.get<scalar>("Prt"));
    const scalarList Prs(dict.lookup("Pr"));
    const wordList heated(dict.lookup("heated"));
    const label nIter(dict.get<label>("iterations"));

    const bool mean = IOobject("UMean", runTime.timeName(), mesh, IOobject::MUST_READ).typeHeaderOk<volVectorField>(true);
    const word tail(mean ? "Mean" : "");
    volVectorField U(IOobject("U" + tail, runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
    surfaceScalarField phi(IOobject("phi" + tail, runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
    autoPtr<volScalarField> nut = readOptional("nut" + tail, mesh);
    if (!nut) nut = readOptional("nut", mesh);
    autoPtr<volScalarField> k = readOptional("k" + tail, mesh);
    if (!k) k = readOptional("k", mesh);
    // a laminar run after a turbulent one, or before it, must not use an eddy viscosity left in the time folder
    const word model(IOdictionary(IOobject("turbulenceProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE)).get<word>("simulationType"));
    if (model == "laminar") { nut.reset(nullptr); k.reset(nullptr); }
    Info<< "RESULT turbulence " << (nut ? "yes" : "no") << endl;

    const scalarField uz(U.primitiveField().component(vector::Z));
    const scalarField& V = mesh.V().field();
    const scalar flow = gSum(uz*V);
    Info<< "RESULT volume " << gSum(V) << " velocity " << flow/gSum(V) << " cells " << returnReduce(mesh.nCells(), sumOp<label>()) << endl;

    forAll(mesh.boundary(), p)
    {
        const fvPatch& P = mesh.boundary()[p];
        if (!isA<wallFvPatch>(P)) continue;
        // wall units from the turbulence kinetic energy or the wall shear, whichever is larger
        scalarField us(sqrt(nu*mag(U.boundaryField()[p].snGrad())));
        if (nut) us = sqrt((nu + nut->boundaryField()[p])*mag(U.boundaryField()[p].snGrad()));
        if (k) us = max(us, pow025(0.09)*sqrt(max(k->boundaryField()[p].patchInternalField()(), scalar(0))));
        const scalarField yp(us/nu/P.deltaCoeffs());
        Info<< "RESULT wall " << P.name() << " area " << gSum(P.magSf()) << " yplus " << gSum(yp*P.magSf())/gSum(P.magSf())
            << " yplusmax " << gMax(yp) << endl;
    }

    // share of the fluid volume and of the flow in slabs across x (finite-gap study)
    {
        const scalar x1 = gMax(mesh.points().component(vector::X)), x0 = gMin(mesh.points().component(vector::X));
        const label nb = 40;
        scalarField vol(nb, 0), flux(nb, 0);
        forAll(V, c)
        {
            const label b = min(nb - 1, max(label(0), label(nb*(mesh.C()[c].x() - x0)/(x1 - x0))));
            vol[b] += V[c];
            flux[b] += V[c]*uz[c];
        }
        reduce(vol, sumOp<scalarField>());
        reduce(flux, sumOp<scalarField>());
        Info<< "RESULT slabs volume";
        forAll(vol, b) Info<< " " << vol[b];
        Info<< " flux";
        forAll(vol, b) Info<< " " << flux[b];
        Info<< endl;
    }

    // cells cut by the plane y = 0.25
    const bool slice = dict.getOrDefault<bool>("slice", false);
    DynamicList<label> cut;
    if (slice)
    {
        forAll(V, c)
        {
            scalar lo = GREAT, hi = -GREAT;
            for (const label q : mesh.cellPoints()[c])
            {
                lo = min(lo, mesh.points()[q].y());
                hi = max(hi, mesh.points()[q].y());
            }
            if (lo <= 0.25 && hi > 0.25) cut.append(c);
        }
    }
    List<scalarField> cutT(heated.size(), scalarField(cut.size(), 0));

    forAll(heated, h)
    {
        const label hp = mesh.boundaryMesh().findPatchID(heated[h]);
        const scalar area = gSum(mesh.boundary()[hp].magSf());
        const scalar G = area/flow;
        forAll(Prs, i)
        {
            const scalar Pr = Prs[i], alpha = nu/Pr;
            volScalarField T(IOobject("T", "0", mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
            refCast<fixedGradientFvPatchScalarField>(T.boundaryFieldRef()[hp]).gradient() = 1.0/alpha;
            volScalarField aEff(IOobject("aEff", runTime.timeName(), mesh), mesh, dimensionedScalar(dimViscosity, alpha));
            if (nut)
            {
                aEff.primitiveFieldRef() += nut->primitiveField()/Prt;
                aEff.correctBoundaryConditions();
                forAll(mesh.boundary(), p)  // periodic patches keep the neighbour value; walls molecular (the flux is imposed)
                    if (!isA<wallFvPatch>(mesh.boundary()[p])) aEff.boundaryFieldRef()[p] = alpha + nut->boundaryField()[p]/Prt;
            }
            volScalarField source(IOobject("source", runTime.timeName(), mesh), mesh, dimensionedScalar(dimTemperature/dimTime, 0));
            source.primitiveFieldRef() = -G*uz;
            scalar residual = 1, before = 0, change = 1;  // change: of the wall superheat over the last 100 iterations
            label it = 0;
            for (; it < nIter && residual > 1e-7 && change > 1e-5; ++it)
            {
                if (it % 100 == 0)
                {
                    const scalarField near(T.boundaryField()[hp].patchInternalField());
                    const scalar now = gSum(near*mesh.boundary()[hp].magSf())/area - gSum(T.primitiveField()*uz*V)/flow;
                    if (it > 100) change = mag(now/before - 1);
                    before = now;
                }
                fvScalarMatrix eqn
                (
                    fvm::div(phi, T, "div(phi,T)") - fvm::Sp(fvc::div(phi), T) - fvm::laplacian(aEff, T, "laplacian(aEff,T)") == source
                );
                eqn.setReference(Pstream::master() ? 0 : -1, 0);
                residual = eqn.solve().initialResidual();
            }
            const scalarField& Ti = T.primitiveField();
            const scalar Tb = gSum(Ti*uz*V)/flow;
            if (i == Prs.size()/2) forAll(cut, c) cutT[h][c] = Ti[cut[c]] - Tb;
            Info<< "RESULT theta " << heated[h] << " Pr " << Pr << " iterations " << it << " residual " << residual << " change " << change;
            forAll(mesh.boundary(), p)
            {
                const fvPatch& P = mesh.boundary()[p];
                if (!isA<wallFvPatch>(P)) continue;
                scalarField Tw(T.boundaryField()[p].patchInternalField());
                if (p == hp)
                {
                    scalarField us(P.size(), SMALL);
                    if (nut)
                    {
                        us = sqrt((nu + nut->boundaryField()[p])*mag(U.boundaryField()[p].snGrad()));
                        if (k) us = max(us, pow025(0.09)*sqrt(max(k->boundaryField()[p].patchInternalField()(), scalar(0))));
                    }
                    forAll(Tw, f)
                    {
                        const scalar y = 1/P.deltaCoeffs()[f], yp = us[f]*y/nu;
                        const scalar laminar = y/alpha;
                        Tw[f] += (nut && yp > 1e-3) ? min(kader(yp, Pr)/us[f], laminar) : laminar;
                    }
                }
                // mean wall temperature above the bulk, per unit kinematic flux
                Info<< " dT_" << P.name() << " " << gSum(Tw*P.magSf())/gSum(P.magSf()) - Tb;
            }
            Info<< endl;
        }
    }
    if (slice)
    {
        OFstream os(runTime.globalPath()/("slice_" + Foam::name(Pstream::myProcNo()) + ".txt"));
        forAll(cut, c)
        {
            os << mesh.C()[cut[c]].x() << ' ' << mesh.C()[cut[c]].z() << ' ' << uz[cut[c]];
            forAll(heated, h) os << ' ' << cutT[h][c];
            os << nl;
        }
    }
    Info<< "End" << endl;
    return 0;
}
