// Build alongside PhaseTracer's example/xSM/run_xSM_OSlike.cpp (918f305).
// Usage: phase_endpoints ms lambda_s lambda_hs
// The driver traces phases only. No bounce actions are evaluated.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <boost/math/tools/minima.hpp>
#include "models/xSM_OSlike.hpp"
#include "phase_finder.hpp"
#include "transition_finder.hpp"
#include "logger.hpp"

std::string trace(double ms, double ls, double lhs, double step) {
    EffectivePotential::xSM_OSlike model(lhs, ls, ms);
    model.set_daisy_method(EffectivePotential::DaisyMethod::Parwani);
    PhaseTracer::PhaseFinder pf(model);
    pf.set_check_vacuum_at_high(false);
    pf.set_seed(0);
    pf.set_dt_start_rel(step);
    pf.find_phases();
    PhaseTracer::TransitionFinder tf(pf);
    tf.set_calculate_action(false);
    tf.find_transitions();
    const auto transitions = tf.get_transitions();
    const PhaseTracer::Transition *best = nullptr;
    for (const auto &tr : transitions) {
        if (tr.message != PhaseTracer::SUCCESS || tr.gamma < .1 ||
            std::abs(tr.false_vacuum[0]) >= 1. || std::abs(tr.false_vacuum[1]) < 1. ||
            std::abs(tr.true_vacuum[1]) >= 1. || std::abs(tr.true_vacuum[0]) < 1.) continue;
        if (!best || tr.gamma > best->gamma) best = &tr;
    }
    if (!best) throw std::runtime_error("no matching singlet-to-Higgs transition");
    const auto &tr = *best;
    const double low = std::max(tr.true_phase.T.front(), tr.false_phase.T.front());
    if (!(low >= 0. && tr.TC - low >= 2.))
        throw std::runtime_error("require Tmin >= 0 and Tc - Tmin >= 2 GeV");

    // Continue each branch along its axis even if it loses transverse stability.
    auto axis_min = [&](int axis, double upper) {
        auto energy = [&](double x) {
            Eigen::VectorXd phi = Eigen::VectorXd::Zero(2);
            phi[axis] = x;
            return model.V(phi, 0.);
        };
        const auto minimum = boost::math::tools::brent_find_minima(energy, 0., upper, 26);
        return std::min(minimum.second, energy(0.));
    };
    const double s0 = std::sqrt(std::max(0., -model.get_mus_sq()/ls));
    const double rho = axis_min(1, 2.*std::max(SM::v, s0)) - axis_min(0, 2.*SM::v);
    std::ostringstream output;
    output << std::setprecision(17) << "bounds " << tr.TC << ' ' << low << '\n'
           << "rho_vac " << rho << '\n';
    for (int i = 0; i <= 64; ++i) {
        const double t = i == 64 ? tr.TC : low + (tr.TC - low)*(i/64.);
        const double gap = pf.delta_potential_at_T(tr.false_phase, tr.true_phase, t);
        output << "gap " << t << ' ' << gap << '\n';
    }
    return output.str();
}

int main(int argc, char **argv) try {
    if (argc != 4) throw std::invalid_argument("expected ms lambda_s lambda_hs");
    const double ms = std::stod(argv[1]), ls = std::stod(argv[2]), lhs = std::stod(argv[3]);
    if (!(ms >= 10 && ms <= 120 && ls >= .01 && ls <= .2 && lhs >= .15 && lhs <= .6))
        throw std::invalid_argument("outside SSM_OS parameter ranges");
    LOGGER(fatal);
    try {
        std::cout << trace(ms, ls, lhs, .01);
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()) != "Failed to find dxdt") throw;
        std::cout << trace(ms, ls, lhs, .0025);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
} catch (...) {
    std::cerr << "PhaseTracer failed to evaluate the OS-like potential\n";
    return 1;
}
