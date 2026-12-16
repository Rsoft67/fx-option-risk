// Small program run in CI under the address, undefined-behaviour and thread sanitizers.
#include <cmath>
#include <cstdio>
#include <vector>

#include "engine.hpp"

int main() {
    const fx::Book book{{1e6, -5e5}, {{0, false, 1e6, 0.98, 0.25, 0.1}, {1, true, -2e6, 1.02, 0.1, 0.07}}};
    const double chol[4] = {0.006, 0.0, 0.002, 0.0035};
    for (const std::size_t n : {1u, 1023u, 1025u, 50001u}) {
        std::vector<double> one(n), many(n);
        fx::simulate(book, chol, 5.0, n, 7, 1.0 / 252, 1, one.data());
        fx::simulate(book, chol, 5.0, n, 7, 1.0 / 252, 8, many.data());
        if (one != many) return std::puts("the number of threads changes the result"), 1;
        double var = 0, es = 0;
        fx::tail_risk(many.data(), n, 0.99, 0.975, &var, &es);
        if (!std::isfinite(var) || !std::isfinite(es)) return std::puts("risk is not finite"), 1;
    }
    std::puts("ok");
    return 0;
}
