// Pricing and simulation core. No dependency outside the C++17 standard library.
#pragma once
#include <cstdint>
#include <vector>

namespace fx {

double norm_cdf(double x);

// Garman-Kohlhagen price of a European option on one unit of foreign currency.
// spot, strike: domestic price of one foreign unit. rd, rf: domestic and foreign rates.
double option_price(bool call, double spot, double strike, double t, double vol, double rd, double rf);

// Positions are in domestic currency (EUR) at today's rate.
struct Option {
    int asset;          // index of the currency
    bool call;
    double notional;    // > 0 long, < 0 short
    double moneyness;   // strike / spot today
    double t;           // years to expiry today
    double vol;         // annual volatility, kept constant over the day
};

struct Book {
    std::vector<double> linear;   // value held in each currency
    std::vector<Option> options;
};

// One-day profit and loss for given log-returns (row = scenario). Options are priced again in every scenario.
void revalue(const Book& book, const double* returns, std::size_t n_scenarios, double dt, double* pnl);

// Correlated returns: chol is the lower Cholesky factor (row-major) of the one-day covariance.
// df <= 2 gives normal returns; df > 2 gives Student-t returns scaled to the same covariance.
// The result depends on the seed only, not on the number of threads.
void simulate(const Book& book, const double* chol, double df, std::size_t n_paths, std::uint64_t seed,
              double dt, int threads, double* pnl);

// Value at risk and expected shortfall, both as positive losses. The input is reordered.
void tail_risk(double* pnl, std::size_t n, double var_level, double es_level, double* var, double* es);

}  // namespace fx
