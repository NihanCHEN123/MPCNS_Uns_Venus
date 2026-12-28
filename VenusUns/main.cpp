// VenusUns <setup-file...> [name=value ...]     four-ion Venus Hall-MHD (run with mpirun, one rank per part file)
#include "app/App.h"
#include "driver/VenusSolver.h"

int main(int argc, char **argv)
{
    return mhd::run_app(argc, argv, "VenusUns", [](MPI_Comm comm, const uns::LocalMesh &lm, const uns::Params &p) {
        venus::VenusSolver solver(comm, lm, venus::VenusParams::from_params(p));
        solver.initialize();
        solver.run();
    });
}
